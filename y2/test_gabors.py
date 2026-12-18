import argparse
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.stats import spearmanr
from models import get_feature_extractor, myConvRNN
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from lib import (
    ideal_observer_2d,
    preprocess,
)


def make_gabors(
    size: int,
    sigma: float,
    theta: torch.Tensor,
    Lambda: float,
    psi: float,
    gamma: float,
    device: torch.device,
) -> torch.Tensor:
    """Draw one or a batch of Gabor patches."""
    sigma_x = sigma
    sigma_y = sigma / gamma

    s = torch.linspace(-1, 1, size, device=device)
    (x, y) = torch.meshgrid(s, s, indexing="ij")
    theta = theta.view(*theta.shape, 1, 1)

    x_theta = x * torch.cos(theta) + y * torch.sin(theta)
    y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

    gb = torch.exp(
        -0.5 * (x_theta**2 / sigma_x**2 + y_theta**2 / sigma_y**2)
    ) * torch.cos(2 * torch.pi / Lambda * x_theta + psi)
    return gb


def angle_diff(a, b):
    """Computes the shortest angular difference (a - b) wrapped to [-pi, pi]."""
    return (a - b + torch.pi) % (2 * torch.pi) - torch.pi


def main(checkpoint):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor = get_feature_extractor(device)
    feature_extractor.eval()

    # All outputs are named after the checkpoint, e.g. evaluation_results_<stem>.json
    out_stem = Path(checkpoint).stem
    try:
        state_dict = torch.load(checkpoint, map_location=device)
    except FileNotFoundError:
        state_dict = None
        out_stem = "untrained"
        print(f"Warning: '{checkpoint}' not found, running with untrained weights.")

    # Infer which heads the model was trained with (see TASK in main_gabors.py)
    if state_dict is None:
        task = "both"
    else:
        has_dec = any(k.startswith("decision_head.") for k in state_dict)
        has_rec = any(k.startswith("decoder.") for k in state_dict)
        task = "both" if has_dec and has_rec else "decision" if has_dec else "reconstruction"
    if task == "reconstruction":
        raise ValueError(
            f"'{checkpoint}' has no decision head (trained with TASK='reconstruction'); "
            "this script evaluates decisions. Decode the reconstructions with "
            "gabor_decode_posterior.py instead."
        )

    mymodel = myConvRNN(task=task, rnn_hidden_size=512, output_size=4)
    if state_dict is not None:
        mymodel.load_state_dict(state_dict)
        print(f"Successfully loaded '{checkpoint}' (task='{task}').")

    mymodel.to(device)
    mymodel.eval()

    # ---------------------------------------------------------
    # PARAMETERS
    # ---------------------------------------------------------
    batch_size = 64

    # Internal RNN noise multiplier set to 0 for pure deterministic evaluation
    C = 0.0
    eps1 = 0.8
    eps2 = (1.0 - eps1**2) ** 0.5

    # Fixed timing at the midpoint of main_gabors.py's training jitter
    # (prestim and delay each 5-15 timesteps during training -> 10 here)
    T_prestim = 0.1
    T_stim_1 = 0.25
    T_stim_2 = 0.25
    T_delay = 0.1
    T_resp = 0.1
    dt = 0.01

    k_1 = 5
    k_2 = 5
    p_1 = 0.5
    p_2 = 0.5
    q = 0.5

    r = (p_1 * (1.0 - p_1) * p_2 * (1.0 - p_2)) ** 0.5
    prob = torch.tensor(
        [
            p_1 * p_2 + q * r,
            p_1 * (1.0 - p_2) - q * r,
            (1.0 - p_1) * p_2 - q * r,
            (1.0 - p_1) * (1.0 - p_2) + q * r,
        ],
        device=device,
    )

    prestim_timesteps = int(T_prestim / dt)
    stim_timesteps_1 = int(T_stim_1 / dt)
    stim_timesteps_2 = int(T_stim_2 / dt)
    delay_timesteps = int(T_delay / dt)
    resp_timesteps = int(T_resp / dt)

    gabor_size = 224
    gabor_sigma = 0.4
    gabor_lambda = 0.25

    # ---------------------------------------------------------
    # BUILD DETERMINISTIC GRID (LATENT SPACE)
    # ---------------------------------------------------------
    print("Generating deterministic test grid...")
    n_c = 37
    n_o = 37

    # Latent space spans [-pi, pi] for both color and orientation
    delta_c_vals = torch.linspace(-torch.pi, torch.pi, n_c)
    delta_o_vals = torch.linspace(-torch.pi, torch.pi, n_o)

    # 36 anchors to ensure the CNN grid aliasing is washed out
    n_targets = 36
    abs_targets_c = torch.linspace(0, 2 * np.pi, n_targets + 1)[:-1]
    abs_targets_o = torch.linspace(0, 2 * np.pi, n_targets + 1)[:-1]

    # Decouple colour and orientation targets
    pair_rng = torch.Generator().manual_seed(1)

    all_target_c, all_dist_c = [], []
    all_target_o, all_dist_o = [], []

    for dc in delta_c_vals:
        for d_o in delta_o_vals:
            perm = torch.randperm(n_targets, generator=pair_rng)
            for tc, t_o in zip(abs_targets_c, abs_targets_o[perm]):
                all_target_c.append(tc.item())
                all_dist_c.append((tc.item() + dc.item()) % (2 * np.pi))
                all_target_o.append(t_o.item())
                all_dist_o.append((t_o.item() + d_o.item()) % (2 * np.pi))

    dataset = TensorDataset(
        torch.tensor(all_target_c, dtype=torch.float32),
        torch.tensor(all_dist_c, dtype=torch.float32),
        torch.tensor(all_target_o, dtype=torch.float32),
        torch.tensor(all_dist_o, dtype=torch.float32),
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model_errors = []
    io_errors = []
    model_c_errors = []
    io_c_errors = []
    # Resultant vector lengths (posterior-uncertainty readout) per feature
    model_R_c_all, model_R_o_all = [], []
    io_R_c_all, io_R_o_all = [], []
    export_data = []

    # ---------------------------------------------------------
    # EVALUATION LOOP
    # ---------------------------------------------------------
    print("Evaluating model...")
    with torch.no_grad():
        for batch_tc, batch_dc, batch_to, batch_do in tqdm(dataloader):
            batch_tc = batch_tc.to(device)
            batch_dc = batch_dc.to(device)
            batch_to = batch_to.to(device)
            batch_do = batch_do.to(device)

            N_batch = batch_tc.size(0)

            # Generate Gabors and divide the latent angle by 2 to map to visual orientation
            raw_images_1 = make_gabors(
                gabor_size, gabor_sigma, batch_to / 2.0, gabor_lambda, 0.0, 1.0, device
            )
            raw_images_2 = make_gabors(
                gabor_size, gabor_sigma, batch_do / 2.0, gabor_lambda, 0.0, 1.0, device
            )

            batch_images_1 = (raw_images_1 + 1.0) / 2.0
            batch_images_2 = (raw_images_2 + 1.0) / 2.0

            batch_inputs_preprocessed_1 = preprocess(batch_images_1, batch_tc, device)
            batch_inputs_preprocessed_2 = preprocess(batch_images_2, batch_dc, device)

            batch_features_1 = feature_extractor(batch_inputs_preprocessed_1)
            batch_features_2 = feature_extractor(batch_inputs_preprocessed_2)

            # Distractor is presented FIRST, target SECOND (matches main_gabors.py)
            # (batch_features_1 = target, batch_features_2 = distractor)
            encoded_stim_1 = mymodel.encode_stimulus(batch_features_2)
            encoded_stim_2 = mymodel.encode_stimulus(batch_features_1)
            blank = torch.zeros_like(encoded_stim_1)
            proj_stim_1 = mymodel.project_input(encoded_stim_1)
            proj_stim_2 = mymodel.project_input(encoded_stim_2)
            proj_blank = mymodel.project_input(blank)

            hidden = mymodel.init_hidden(N_batch, device)
            eta_tilde = torch.randn_like(hidden)
            outputs = []

            for t in range(prestim_timesteps):
                hidden = mymodel.step(
                    hidden, proj_blank, eta_tilde * C, return_output=False
                )
            for t in range(stim_timesteps_1):
                hidden = mymodel.step(
                    hidden, proj_stim_1, eta_tilde * C, return_output=False
                )
            for t in range(stim_timesteps_2):
                hidden = mymodel.step(
                    hidden, proj_stim_2, eta_tilde * C, return_output=False
                )
            for t in range(delay_timesteps):
                hidden = mymodel.step(
                    hidden, proj_blank, eta_tilde * C, return_output=False
                )
            for t in range(resp_timesteps):
                hidden, out = mymodel.step(
                    hidden, proj_blank, eta_tilde * C, return_output=True
                )
                outputs.append(out)

            # -- Extact Model ORIENTATION --
            # task="both" returns (decision, reconstruction); task="decision" returns decision only
            decisions = torch.stack(
                [o[0] if task == "both" else o for o in outputs], dim=1
            )
            mean_decisions = decisions.mean(dim=1)
            # Indices 2 and 3 correspond to the orientation cos/sin outputs
            model_ori_angles = torch.atan2(mean_decisions[:, 3], mean_decisions[:, 2])
            # Indices 0 and 1 correspond to the color cos/sin outputs
            model_color_angles = torch.atan2(mean_decisions[:, 1], mean_decisions[:, 0])

            # -- Extract IO ORIENTATION and COLOR --
            io_outputs = ideal_observer_2d(
                batch_tc, batch_to, batch_dc, batch_do, k_1, k_2, prob, device
            )
            io_ori_angles = torch.atan2(io_outputs[:, 3], io_outputs[:, 2])
            io_color_angles = torch.atan2(io_outputs[:, 1], io_outputs[:, 0])

            # -- Compute ORIENTATION Biases (Response - Target) --
            # Note: We divide the error by 2 to map it from Latent Error to Visual Error!
            model_err = angle_diff(model_ori_angles, batch_to) / 2.0
            io_err = angle_diff(io_ori_angles, batch_to) / 2.0

            # -- Compute COLOR Biases (Response - Target), already in hue angle --
            model_c_err = angle_diff(model_color_angles, batch_tc)
            io_c_err = angle_diff(io_color_angles, batch_tc)

            # -- Resultant vector lengths --
            model_R_c = mean_decisions[:, :2].norm(dim=-1)
            model_R_o = mean_decisions[:, 2:].norm(dim=-1)
            io_R_c = io_outputs[:, :2].norm(dim=-1)
            io_R_o = io_outputs[:, 2:].norm(dim=-1)

            model_errors.append(model_err.cpu())
            io_errors.append(io_err.cpu())
            model_c_errors.append(model_c_err.cpu())
            io_c_errors.append(io_c_err.cpu())
            model_R_c_all.append(model_R_c.cpu())
            model_R_o_all.append(model_R_o.cpu())
            io_R_c_all.append(io_R_c.cpu())
            io_R_o_all.append(io_R_o.cpu())

            # -- Collect Data for JSON Export --
            tc_list = batch_tc.cpu().tolist()
            dc_list = batch_dc.cpu().tolist()
            # Divide orientations by 2 before exporting so downstream R scripts parse them as visual degrees natively
            t_ori_list = (batch_to.cpu() / 2.0).tolist()
            d_ori_list = (batch_do.cpu() / 2.0).tolist()
            m_o_resp_list = (model_ori_angles.cpu() / 2.0).tolist()
            io_o_resp_list = (io_ori_angles.cpu() / 2.0).tolist()
            m_o_err_list = model_err.cpu().tolist()
            io_o_err_list = io_err.cpu().tolist()
            m_c_resp_list = model_color_angles.cpu().tolist()
            io_c_resp_list = io_color_angles.cpu().tolist()
            m_c_err_list = model_c_err.cpu().tolist()
            io_c_err_list = io_c_err.cpu().tolist()
            m_R_c_list = model_R_c.cpu().tolist()
            m_R_o_list = model_R_o.cpu().tolist()
            io_R_c_list = io_R_c.cpu().tolist()
            io_R_o_list = io_R_o.cpu().tolist()

            for i in range(N_batch):
                export_data.append(
                    {
                        "target_color_rad": tc_list[i],
                        "distractor_color_rad": dc_list[i],
                        "target_ori_rad": t_ori_list[i],
                        "distractor_ori_rad": d_ori_list[i],
                        "model_ori_response_rad": m_o_resp_list[i],
                        "io_ori_response_rad": io_o_resp_list[i],
                        "model_ori_bias_rad": m_o_err_list[i],
                        "io_ori_bias_rad": io_o_err_list[i],
                        "model_color_response_rad": m_c_resp_list[i],
                        "io_color_response_rad": io_c_resp_list[i],
                        "model_color_bias_rad": m_c_err_list[i],
                        "io_color_bias_rad": io_c_err_list[i],
                        "model_color_R": m_R_c_list[i],
                        "model_ori_R": m_R_o_list[i],
                        "io_color_R": io_R_c_list[i],
                        "io_ori_R": io_R_o_list[i],
                    }
                )

    # ---------------------------------------------------------
    # EXPORT RESULTS
    # ---------------------------------------------------------
    json_path = f"evaluation_results_{out_stem}.json"
    print(f"Exporting raw results to '{json_path}'...")
    with open(json_path, "w") as f:
        json.dump(export_data, f)

    # ---------------------------------------------------------
    # MATPLOTLIB QUICK VISUALIZATION
    # ---------------------------------------------------------
    model_errors = torch.cat(model_errors).view(n_c, n_o, n_targets)
    io_errors = torch.cat(io_errors).view(n_c, n_o, n_targets)

    # Average over absolute target baselines
    model_bias_rad = model_errors.mean(dim=2)
    io_bias_rad = io_errors.mean(dim=2)

    model_bias_deg = torch.rad2deg(model_bias_rad)
    io_bias_deg = torch.rad2deg(io_bias_rad)

    # Delta axes in degrees for plotting
    # Orientation is divided by 2 to reflect physical visual degrees [-90, 90]
    delta_c_deg = torch.rad2deg(delta_c_vals).numpy()
    delta_o_deg = torch.rad2deg(delta_o_vals).numpy() / 2.0

    # Color biases, same grid layout (n_c, n_o, n_targets)
    model_c_bias_deg = torch.rad2deg(
        torch.cat(model_c_errors).view(n_c, n_o, n_targets).mean(dim=2)
    )
    io_c_bias_deg = torch.rad2deg(
        torch.cat(io_c_errors).view(n_c, n_o, n_targets).mean(dim=2)
    )

    # Row 1: 1D bias curves per dimension.
    # Row 2: 2D orientation-bias heatmaps. Row 3: 2D color-bias heatmaps.
    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    ax_ori, ax_color = axes[0]
    ax_model2d, ax_io2d = axes[1]
    ax_model2d_c, ax_io2d_c = axes[2]

    # 1a. 1D Orientation Bias vs delta orientation (averaged over delta color, dim=0)
    model_bias_1d = model_bias_deg.mean(dim=0).numpy()
    io_bias_1d = io_bias_deg.mean(dim=0).numpy()

    ax_ori.plot(
        delta_o_deg, model_bias_1d, label="Model Bias", color="blue", linewidth=2
    )
    ax_ori.plot(
        delta_o_deg,
        io_bias_1d,
        label="Ideal Observer",
        color="red",
        linestyle="--",
        linewidth=2,
    )
    ax_ori.axhline(0, color="black", linestyle=":", alpha=0.5)
    ax_ori.set_xlabel(r"$\Delta$ Orientation (Distractor - Target) [visual deg]")
    ax_ori.set_ylabel("Mean Orientation Bias (Response - Target) [visual deg]")
    ax_ori.set_title(r"1D Orientation Bias (Averaged over all $\Delta$ colors)")
    ax_ori.legend()
    ax_ori.grid(True, alpha=0.3)
    ax_ori.set_xlim([-90, 90])

    # 1b. 1D Color Bias vs delta color (averaged over delta orientation, dim=1)
    model_c_bias_1d = model_c_bias_deg.mean(dim=1).numpy()
    io_c_bias_1d = io_c_bias_deg.mean(dim=1).numpy()

    ax_color.plot(
        delta_c_deg, model_c_bias_1d, label="Model Bias", color="blue", linewidth=2
    )
    ax_color.plot(
        delta_c_deg,
        io_c_bias_1d,
        label="Ideal Observer",
        color="red",
        linestyle="--",
        linewidth=2,
    )
    ax_color.axhline(0, color="black", linestyle=":", alpha=0.5)
    ax_color.set_xlabel(r"$\Delta$ Color (Distractor - Target) [deg]")
    ax_color.set_ylabel("Mean Color Bias (Response - Target) [deg]")
    ax_color.set_title(r"1D Color Bias (Averaged over all $\Delta$ orientations)")
    ax_color.legend()
    ax_color.grid(True, alpha=0.3)
    ax_color.set_xlim([-180, 180])

    # 2D Heatmaps
    # Extent mapping [X_min, X_max, Y_min, Y_max] = [Color, Orientation]
    extent = [-180, 180, -90, 90]

    def plot_heatmap_pair(
        ax_model,
        ax_io,
        model_vals,
        io_vals,
        dim_name,
        unit,
        quantity="Bias",
        cmap="coolwarm",
        diverging=True,
    ):
        if diverging:
            abs_max = max(model_vals.abs().max().item(), io_vals.abs().max().item())
        for ax, vals, who in [
            (ax_model, model_vals, "Model"),
            (ax_io, io_vals, "Ideal Observer"),
        ]:
            if diverging:
                vmin, vmax = -abs_max, abs_max
            else:
                vmin, vmax = vals.min().item(), vals.max().item()
            im = ax.imshow(
                vals.T,
                origin="lower",
                extent=extent,
                cmap=cmap,
                aspect="auto",
                vmin=vmin,
                vmax=vmax,
            )
            ax.set_title(f"{who} 2D {dim_name} {quantity}")
            ax.set_xlabel(r"$\Delta$ Color (Distractor - Target) [deg]")
            ax.set_ylabel(r"$\Delta$ Orientation (Distractor - Target) [visual deg]")
            ax.figure.colorbar(
                im,
                ax=ax,
                fraction=0.046,
                pad=0.04,
                label=f"{dim_name} {quantity}" + (f" ({unit})" if unit else ""),
            )

    # 2. Orientation bias heatmaps (Model, Ideal Observer)
    plot_heatmap_pair(
        ax_model2d, ax_io2d, model_bias_deg, io_bias_deg, "Orientation", "visual deg"
    )

    # 3. Color bias heatmaps (Model, Ideal Observer)
    plot_heatmap_pair(
        ax_model2d_c, ax_io2d_c, model_c_bias_deg, io_c_bias_deg, "Color", "deg"
    )

    fig.tight_layout()
    plot_path = f"evaluation_plots_{out_stem}.png"
    fig.savefig(plot_path, dpi=300)
    print(f"Plots saved as '{plot_path}'.")

    # ---------------------------------------------------------
    # UNCERTAINTY FIGURE: RESULTANT VECTOR LENGTH (R)
    # ---------------------------------------------------------
    def grid_mean(chunks):
        return torch.cat(chunks).view(n_c, n_o, n_targets).mean(dim=2)

    model_R_c = grid_mean(model_R_c_all)
    model_R_o = grid_mean(model_R_o_all)
    io_R_c = grid_mean(io_R_c_all)
    io_R_o = grid_mean(io_R_o_all)

    fig_R, axes_R = plt.subplots(4, 2, figsize=(14, 20))
    ax_R_ori, ax_R_color = axes_R[0]

    # Row 1: 1D R curves (orientation averaged over delta color, and vice versa)
    for ax, x, m, i, xlabel, title, xlim in [
        (
            ax_R_ori,
            delta_o_deg,
            model_R_o.mean(dim=0),
            io_R_o.mean(dim=0),
            r"$\Delta$ Orientation (Distractor - Target) [visual deg]",
            r"1D Orientation R (Averaged over all $\Delta$ colors)",
            [-90, 90],
        ),
        (
            ax_R_color,
            delta_c_deg,
            model_R_c.mean(dim=1),
            io_R_c.mean(dim=1),
            r"$\Delta$ Color (Distractor - Target) [deg]",
            r"1D Color R (Averaged over all $\Delta$ orientations)",
            [-180, 180],
        ),
    ]:
        ax.plot(x, m.numpy(), label="Model", color="blue", linewidth=2)
        ax.plot(
            x,
            i.numpy(),
            label="Ideal Observer",
            color="red",
            linestyle="--",
            linewidth=2,
        )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Resultant length R")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlim(xlim)

    # Rows 2-3: R heatmaps, sequential colormap, per-panel scale
    plot_heatmap_pair(
        axes_R[1, 0],
        axes_R[1, 1],
        model_R_o,
        io_R_o,
        "Orientation",
        None,
        quantity="R",
        cmap="Blues",
        diverging=False,
    )
    plot_heatmap_pair(
        axes_R[2, 0],
        axes_R[2, 1],
        model_R_c,
        io_R_c,
        "Color",
        None,
        quantity="R",
        cmap="Blues",
        diverging=False,
    )

    # Row 4: model R vs IO R per grid cell, colored by |delta| of that feature.
    scatter_cmap = ListedColormap(plt.cm.Blues(np.linspace(0.3, 1.0, 256)))
    abs_dc = np.abs(delta_c_deg)[:, None].repeat(n_o, axis=1)
    abs_do = np.abs(delta_o_deg)[None, :].repeat(n_c, axis=0)
    for ax, m, i, abs_delta, dim_name, unit in [
        (axes_R[3, 0], model_R_o, io_R_o, abs_do, "Orientation", "visual deg"),
        (axes_R[3, 1], model_R_c, io_R_c, abs_dc, "Color", "deg"),
    ]:
        x, y = i.flatten().numpy(), m.flatten().numpy()
        rho = spearmanr(x, y).statistic
        sc = ax.scatter(
            x, y, c=abs_delta.flatten(), cmap=scatter_cmap, s=12, edgecolors="none"
        )
        lo = min(x.min(), y.min())
        hi = max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], color="black", linestyle=":", alpha=0.5)
        ax.set_xlabel(f"Ideal Observer {dim_name} R")
        ax.set_ylabel(f"Model {dim_name} R")
        ax.set_title(
            f"{dim_name} R per grid cell (Spearman $\\rho$ = {rho:.2f}; dotted = identity)"
        )
        ax.grid(True, alpha=0.3)
        fig_R.colorbar(
            sc, ax=ax, fraction=0.046, pad=0.04, label=rf"|$\Delta$ {dim_name}| ({unit})"
        )

    fig_R.tight_layout()
    plot_path_R = f"evaluation_plots_R_{out_stem}.png"
    fig_R.savefig(plot_path_R, dpi=300)
    print(f"Uncertainty plots saved as '{plot_path_R}'.")
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained main_gabors.py model against the ideal observer."
    )
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default="2d_conv_rnn_decision_gabors_nonoise.pth",
        help="Path to the .pth state dict (default: %(default)s). Output files "
        "are named after its stem.",
    )
    main(parser.parse_args().checkpoint)
