import torch
from torch.utils.data import TensorDataset, DataLoader
from matplotlib import pyplot as plt
import numpy as np
from tqdm import tqdm
import json
from torch.nn import functional as F
from torchvision.transforms import functional as tF
from odak.learn.perception import MetamerMSELoss

from lib import gen_metamer, get_batch_rgb
from models import myConvRNN, get_feature_extractor


def make_gabors(
    size: int,
    sigma: float,
    theta: torch.Tensor,
    Lambda: float,
    psi: float,
    gamma: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.linspace(-1, 1, size, device=device)
    x, y = torch.meshgrid(s, s, indexing="ij")
    theta = theta.view(*theta.shape, 1, 1)

    x_theta = x * torch.cos(theta) + y * torch.sin(theta)
    y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

    envelope = torch.exp(
        -0.5 * (x_theta**2 / sigma**2 + y_theta**2 / (sigma / gamma) ** 2)
    )
    carrier = torch.cos(2 * torch.pi / Lambda * x_theta + psi)

    return envelope * carrier, envelope


def make_stimuli(angles, colors, device):
    gabor_size = 112
    gabor_sigma = 0.4
    gabor_lambda = 0.25
    canvas_size = 224
    background_value = 0.5
    offset_y, offset_x = 56, 56  # centred; matches metamer_rnn.py

    raw_gabor, envelope = make_gabors(
        gabor_size, gabor_sigma, angles, gabor_lambda, 0.0, 1.0, device
    )

    raw_gabor = raw_gabor.unsqueeze(1)
    envelope = envelope.unsqueeze(1)

    padding = (
        offset_x,
        canvas_size - (offset_x + gabor_size),
        offset_y,
        canvas_size - (offset_y + gabor_size),
    )
    canvas_gabor = F.pad(raw_gabor, padding, value=0.0)
    canvas_alpha = F.pad(envelope, padding, value=0.0)

    color_rgb = get_batch_rgb(colors, device).view(-1, 3, 1, 1)

    stimuli = (
        canvas_alpha * ((canvas_gabor + 1.0) / 2.0 * color_rgb)
        + (1 - canvas_alpha) * background_value
    )
    return stimuli


def angle_diff(a, b):
    return (a - b + torch.pi) % (2 * torch.pi) - torch.pi


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)  # one seed for reproducibility; metamer noise varies per batch

    metamer_generator = MetamerMSELoss(
        alpha=0.5,
        real_image_width=1,
        real_viewing_distance=1,
        n_pyramid_levels=5,
        n_orientations=4,
        device=device,
    )

    feature_extractor = get_feature_extractor(device)
    feature_extractor.eval()

    mymodel = myConvRNN(task="both", rnn_hidden_size=512, output_size=4, tau=0.1)
    try:
        mymodel.load_state_dict(torch.load("2d_conv_metamers_tau_0_1_fix.pth", map_location=device))
        print("Successfully loaded checkpoint.")
    except FileNotFoundError:
        print("Warning: checkpoint not found, using untrained weights.")

    mymodel.to(device)
    mymodel.eval()

    # ---------------------------------------------------------
    # PARAMETERS
    # ---------------------------------------------------------
    batch_size = 64  # same as test_gabors.py

    C = 0.0

    T_prestim = 0.1
    T_stim_1 = 0.25
    T_stim_2 = 0.25
    T_delay = 0.1
    T_resp = 0.1
    dt = 0.01

    prestim_timesteps = int(T_prestim / dt)
    stim_timesteps_1 = int(T_stim_1 / dt)
    stim_timesteps_2 = int(T_stim_2 / dt)
    delay_timesteps = int(T_delay / dt)
    resp_timesteps = int(T_resp / dt)

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # ---------------------------------------------------------
    # BUILD DETERMINISTIC GRID
    # ---------------------------------------------------------
    print("Generating deterministic test grid...")
    n_c = 37  # same grid as test_gabors.py
    n_s = 37

    # Latent space spans [-pi, pi] for both color and shape
    delta_c_vals = torch.linspace(-torch.pi, torch.pi, n_c)
    delta_s_vals = torch.linspace(-torch.pi, torch.pi, n_s)

    # 36 anchors so per-target biases average out (as in test_gabors.py)
    n_targets = 36
    abs_targets_c = torch.linspace(0, 2 * np.pi, n_targets + 1)[:-1]
    abs_targets_s = torch.linspace(0, 2 * np.pi, n_targets + 1)[:-1]

    pair_rng = torch.Generator().manual_seed(1)

    all_target_c, all_dist_c = [], []
    all_target_s, all_dist_s = [], []

    for dc in delta_c_vals:
        for ds in delta_s_vals:
            perm = torch.randperm(n_targets, generator=pair_rng)
            for tc, ts in zip(abs_targets_c, abs_targets_s[perm]):
                all_target_c.append(tc.item())
                all_dist_c.append((tc.item() + dc.item()) % (2 * np.pi))
                all_target_s.append(ts.item())
                all_dist_s.append((ts.item() + ds.item()) % (2 * np.pi))

    dataset = TensorDataset(
        torch.tensor(all_target_c, dtype=torch.float32),
        torch.tensor(all_dist_c, dtype=torch.float32),
        torch.tensor(all_target_s, dtype=torch.float32),
        torch.tensor(all_dist_s, dtype=torch.float32),
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model_c_errors, model_s_errors = [], []
    export_data = []

    # ---------------------------------------------------------
    # EVALUATION LOOP
    # ---------------------------------------------------------
    print("Evaluating model...")
    with torch.no_grad():
        for batch_tc, batch_dc, batch_ts, batch_ds in tqdm(dataloader):
            batch_tc, batch_dc = batch_tc.to(device), batch_dc.to(device)
            batch_ts, batch_ds = batch_ts.to(device), batch_ds.to(device)

            N_batch = batch_tc.size(0)

            # Distractor = Pre-saccadic, Target = Post-saccadic
            ground_truth = make_stimuli(batch_ts / 2.0, batch_tc, device)
            distractors = make_stimuli(batch_ds / 2.0, batch_dc, device)

            pre_saccadic = gen_metamer(metamer_generator, distractors, [0.25, 0.75])
            post_saccadic = gen_metamer(metamer_generator, ground_truth, [0.75, 0.75])

            batch_features_1 = feature_extractor(
                tF.normalize(pre_saccadic, mean=mean, std=std)
            )
            batch_features_2 = feature_extractor(
                tF.normalize(post_saccadic, mean=mean, std=std)
            )

            encoded_stim_1 = mymodel.encode_stimulus(batch_features_1)
            encoded_stim_2 = mymodel.encode_stimulus(batch_features_2)
            blank = torch.zeros_like(encoded_stim_1)
            proj_stim_1 = mymodel.project_input(encoded_stim_1)
            proj_stim_2 = mymodel.project_input(encoded_stim_2)
            proj_blank = mymodel.project_input(blank)

            hidden = mymodel.init_hidden(N_batch, device)
            eta_tilde = torch.randn_like(hidden)
            outputs = []

            for _ in range(prestim_timesteps):
                hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)
            for _ in range(stim_timesteps_1):
                hidden = mymodel.step(
                    hidden, proj_stim_1, eta_tilde * C, return_output=False
                )
            for _ in range(stim_timesteps_2):
                hidden = mymodel.step(
                    hidden, proj_stim_2, eta_tilde * C, return_output=False
                )
            for _ in range(delay_timesteps):
                hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)
            for _ in range(resp_timesteps):
                hidden, out = mymodel.step(
                    hidden, proj_blank, eta_tilde * C, return_output=True
                )
                outputs.append(out)

            decisions = torch.stack([o[0] for o in outputs], dim=1)
            mean_decisions = decisions.mean(dim=1)

            model_color_angles = torch.atan2(mean_decisions[:, 1], mean_decisions[:, 0])
            model_shape_angles = torch.atan2(mean_decisions[:, 3], mean_decisions[:, 2])

            # Compute biases relative to the Post-Saccadic Target
            model_c_err = angle_diff(model_color_angles, batch_tc)
            model_s_err = angle_diff(model_shape_angles, batch_ts) / 2.0

            model_c_errors.append(model_c_err.cpu())
            model_s_errors.append(model_s_err.cpu())

            tc_list, dc_list = batch_tc.cpu().tolist(), batch_dc.cpu().tolist()
            ts_list, ds_list = (
                (batch_ts.cpu() / 2.0).tolist(),
                (batch_ds.cpu() / 2.0).tolist(),
            )
            mc_resp, ms_resp = (
                model_color_angles.cpu().tolist(),
                (model_shape_angles.cpu() / 2.0).tolist(),
            )
            mc_err, ms_err = model_c_err.cpu().tolist(), model_s_err.cpu().tolist()

            for i in range(N_batch):
                export_data.append(
                    {
                        "post_color_rad": tc_list[i],
                        "pre_color_rad": dc_list[i],
                        "post_shape_rad": ts_list[i],
                        "pre_shape_rad": ds_list[i],
                        "model_color_resp_rad": mc_resp[i],
                        "model_shape_resp_rad": ms_resp[i],
                        "model_color_bias_rad": mc_err[i],
                        "model_shape_bias_rad": ms_err[i],
                    }
                )

    # ---------------------------------------------------------
    # EXPORT RESULTS
    # ---------------------------------------------------------
    json_path = "evaluation_results_metamers_tau_0_1_fix.json"
    with open(json_path, "w") as f:
        json.dump(export_data, f)
    print(f"Exported raw results to '{json_path}'.")

    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    model_c_errors = torch.cat(model_c_errors).view(n_c, n_s, n_targets)
    model_s_errors = torch.cat(model_s_errors).view(n_c, n_s, n_targets)

    bias_c_rad = model_c_errors.mean(dim=2)
    bias_s_rad = model_s_errors.mean(dim=2)

    bias_c_deg = torch.rad2deg(bias_c_rad).numpy()
    bias_s_deg = torch.rad2deg(bias_s_rad).numpy()

    delta_c_deg = torch.rad2deg(delta_c_vals).numpy()
    delta_s_deg = torch.rad2deg(delta_s_vals).numpy() / 2.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. 1D Plot: Trans-Saccadic Integration (Ori)
    mean_integration_curve = bias_s_deg.mean(axis=0)

    axes[0].plot(
        delta_s_deg,
        mean_integration_curve,
        color="blue",
        linewidth=2,
        marker="o",
        markersize=4,
    )
    axes[0].axhline(0, color="black", linestyle=":", alpha=0.5)
    axes[0].set_xlabel(r"$\Delta$ Orientation (Pre-Saccadic - Post-Saccadic) [deg]")
    axes[0].set_ylabel("Response Bias [deg]")
    axes[0].set_title(r"Orientation Report Bias as a function of $\Delta$ Orientation")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([-90, 90])

    # 2. 1D Plot: Trans-Saccadic Integration (Color)
    mean_integration_curve = bias_c_deg.mean(axis=1)

    axes[1].plot(
        delta_c_deg,
        mean_integration_curve,
        color="blue",
        linewidth=2,
        marker="o",
        markersize=4,
    )
    axes[1].axhline(0, color="black", linestyle=":", alpha=0.5)
    axes[1].set_xlabel(r"$\Delta$ Color (Pre-Saccadic - Post-Saccadic) [deg]")
    axes[1].set_ylabel("Response Bias [deg]")
    axes[1].set_title(r"Color Report Bias as a function of $\Delta$ Color")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim([-180, 180])

    # 2. 2D Heatmap: Shape Bias
    extent = [-90, 90, -180, 180]
    abs_max = max(abs(bias_s_deg.min()), abs(bias_s_deg.max()))

    im2 = axes[2].imshow(
        bias_s_deg,
        origin="lower",
        extent=extent,
        cmap="coolwarm",
        aspect="auto",
        vmin=-abs_max,
        vmax=abs_max,
    )
    axes[2].set_title(
        r"Orientation Report Bias as a function of $\Delta$ color and $\Delta$ ori"
    )
    axes[2].set_ylabel(r"$\Delta$ Color (Pre - Post) [deg]")
    axes[2].set_xlabel(r"$\Delta$ Orientation (Pre - Post) [deg]")
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Report Bias (deg)")

    plt.tight_layout()
    imfilename = "evaluation_plots_metamers_tau_0_1_fix.png"
    plt.savefig(imfilename, dpi=300)
    print(f"Plots saved as {imfilename}.")


if __name__ == "__main__":
    main()
