import torch
from torch.utils.data import TensorDataset, DataLoader
from matplotlib import pyplot as plt
import numpy as np
from tqdm import tqdm
import json

from lib import (
    preprocess,
    ideal_observer_2d,
    get_batch_rgb,
)
from models import myConvRNN, get_feature_extractor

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

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_extractor = get_feature_extractor(device)
    feature_extractor.eval()

    mymodel = myConvRNN(task="both", rnn_hidden_size=512, output_size=4)
    
    checkpoint = "2d_conv_rnn_both_gabors_q9_target2.pth"
    try:
        mymodel.load_state_dict(torch.load(checkpoint, map_location=device))
        print(f"Successfully loaded '{checkpoint}'.")
    except FileNotFoundError:
        print(f"Warning: '{checkpoint}' not found, running with untrained weights.")
    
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

    k_1 = 3
    k_2 = 8
    p_1 = 0.5
    p_2 = 0.5
    q = 0.9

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
    n_s = 37 

    # Latent space spans [-pi, pi] for both color and shape
    delta_c_vals = torch.linspace(-torch.pi, torch.pi, n_c)
    delta_s_vals = torch.linspace(-torch.pi, torch.pi, n_s) 

    # 36 anchors to ensure the CNN grid aliasing is washed out
    n_targets = 36 
    abs_targets_c = torch.linspace(0, 2*np.pi, n_targets+1)[:-1]
    abs_targets_s = torch.linspace(0, 2*np.pi, n_targets+1)[:-1]

    all_target_c, all_dist_c = [], []
    all_target_s, all_dist_s = [], []

    for dc in delta_c_vals:
        for ds in delta_s_vals:
            for tc, ts in zip(abs_targets_c, abs_targets_s):
                all_target_c.append(tc.item())
                all_dist_c.append((tc.item() + dc.item()) % (2*np.pi))
                all_target_s.append(ts.item())
                all_dist_s.append((ts.item() + ds.item()) % (2*np.pi))

    dataset = TensorDataset(
        torch.tensor(all_target_c, dtype=torch.float32),
        torch.tensor(all_dist_c, dtype=torch.float32),
        torch.tensor(all_target_s, dtype=torch.float32),
        torch.tensor(all_dist_s, dtype=torch.float32)
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model_errors = []
    io_errors = []
    export_data = []

    # ---------------------------------------------------------
    # EVALUATION LOOP
    # ---------------------------------------------------------
    print("Evaluating model...")
    with torch.no_grad():
        for batch_tc, batch_dc, batch_ts, batch_ds in tqdm(dataloader):
            batch_tc = batch_tc.to(device)
            batch_dc = batch_dc.to(device)
            batch_ts = batch_ts.to(device)
            batch_ds = batch_ds.to(device)
            
            N_batch = batch_tc.size(0)

            # Generate Gabors and divide the latent angle by 2 to map to visual orientation
            raw_images_1 = make_gabors(gabor_size, gabor_sigma, batch_ts / 2.0, gabor_lambda, 0.0, 1.0, device)
            raw_images_2 = make_gabors(gabor_size, gabor_sigma, batch_ds / 2.0, gabor_lambda, 0.0, 1.0, device)
            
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
                hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)
            for t in range(stim_timesteps_1):
                hidden = mymodel.step(hidden, proj_stim_1, eta_tilde * C, return_output=False)
            for t in range(stim_timesteps_2):
                hidden = mymodel.step(hidden, proj_stim_2, eta_tilde * C, return_output=False)
            for t in range(delay_timesteps):
                hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)
            for t in range(resp_timesteps):
                hidden, out = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=True)
                outputs.append(out)

            # -- Extact Model SHAPE -- 
            decisions = torch.stack([o[0] for o in outputs], dim=1)
            mean_decisions = decisions.mean(dim=1)
            # Indices 2 and 3 correspond to the shape cos/sin outputs
            model_shape_angles = torch.atan2(mean_decisions[:, 3], mean_decisions[:, 2])

            # -- Extract IO SHAPE --
            io_outputs = ideal_observer_2d(batch_tc, batch_ts, batch_dc, batch_ds, k_1, k_2, prob, device)
            io_shape_angles = torch.atan2(io_outputs[:, 3], io_outputs[:, 2])

            # -- Compute SHAPE Biases (Response - Target) --
            # Note: We divide the error by 2 to map it from Latent Error to Visual Error!
            model_err = angle_diff(model_shape_angles, batch_ts) / 2.0
            io_err = angle_diff(io_shape_angles, batch_ts) / 2.0

            model_errors.append(model_err.cpu())
            io_errors.append(io_err.cpu())

            # -- Collect Data for JSON Export --
            tc_list = batch_tc.cpu().tolist()
            dc_list = batch_dc.cpu().tolist()
            # Divide shapes by 2 before exporting so downstream R scripts parse them as visual degrees natively
            ts_list = (batch_ts.cpu() / 2.0).tolist()
            ds_list = (batch_ds.cpu() / 2.0).tolist()
            m_resp_list = (model_shape_angles.cpu() / 2.0).tolist()
            io_resp_list = (io_shape_angles.cpu() / 2.0).tolist()
            m_err_list = model_err.cpu().tolist()
            io_err_list = io_err.cpu().tolist()

            for i in range(N_batch):
                export_data.append({
                    "target_color_rad": tc_list[i],
                    "distractor_color_rad": dc_list[i],
                    "target_shape_rad": ts_list[i],      
                    "distractor_shape_rad": ds_list[i],  
                    "model_response_rad": m_resp_list[i],
                    "io_response_rad": io_resp_list[i],
                    # Reusing the 'model_bias_rad' key so your old R and Python plotting scripts still work out of the box!
                    "model_bias_rad": m_err_list[i],
                    "io_bias_rad": io_err_list[i]
                })

    # ---------------------------------------------------------
    # EXPORT RESULTS
    # ---------------------------------------------------------
    json_path = "evaluation_results_gabors_shape_q9_target2.json"
    print(f"Exporting raw results to '{json_path}'...")
    with open(json_path, "w") as f:
        json.dump(export_data, f)

    # ---------------------------------------------------------
    # MATPLOTLIB QUICK VISUALIZATION
    # ---------------------------------------------------------
    model_errors = torch.cat(model_errors).view(n_c, n_s, n_targets)
    io_errors = torch.cat(io_errors).view(n_c, n_s, n_targets)

    # Average over absolute target baselines
    model_bias_rad = model_errors.mean(dim=2)
    io_bias_rad = io_errors.mean(dim=2)

    model_bias_deg = torch.rad2deg(model_bias_rad)
    io_bias_deg = torch.rad2deg(io_bias_rad)
    
    # Delta axes in degrees for plotting 
    # Shape is divided by 2 to reflect physical visual degrees [-90, 90]
    delta_c_deg = torch.rad2deg(delta_c_vals).numpy()
    delta_s_deg = torch.rad2deg(delta_s_vals).numpy() / 2.0

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. 1D Line Plot
    model_bias_1d = model_bias_deg.mean(dim=0).numpy() # Notice we mean over dim=0 (Colors) to plot a shape line
    io_bias_1d = io_bias_deg.mean(dim=0).numpy()

    axes[0].plot(delta_s_deg, model_bias_1d, label='Model Bias', color='blue', linewidth=2)
    axes[0].plot(delta_s_deg, io_bias_1d, label='Ideal Observer', color='red', linestyle='--', linewidth=2)
    axes[0].axhline(0, color='black', linestyle=':', alpha=0.5)
    axes[0].set_xlabel(r'$\Delta$ Shape (Distractor - Target) [visual deg]')
    axes[0].set_ylabel('Mean Shape Bias (Response - Target) [visual deg]')
    axes[0].set_title(r'1D Shape Bias (Averaged over all $\Delta$ colors)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([-90, 90])

    # Plot Configuration for 2D Heatmaps
    # Extent mapping [X_min, X_max, Y_min, Y_max] = [Color, Shape]
    extent = [-180, 180, -90, 90] 
    vmin = min(model_bias_deg.min().item(), io_bias_deg.min().item())
    vmax = max(model_bias_deg.max().item(), io_bias_deg.max().item())
    abs_max = max(abs(vmin), abs(vmax))
    vmin, vmax = -abs_max, abs_max

    # 2. 2D Heatmap: Model
    im1 = axes[1].imshow(
        model_bias_deg.T, origin='lower', extent=extent,
        cmap='coolwarm', aspect='auto', vmin=vmin, vmax=vmax
    )
    axes[1].set_title('Model 2D Shape Bias')
    axes[1].set_xlabel(r'$\Delta$ Color (Distractor - Target) [deg]')
    axes[1].set_ylabel(r'$\Delta$ Shape (Distractor - Target) [visual deg]')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Shape Bias (visual deg)")

    # 3. 2D Heatmap: Ideal Observer
    im2 = axes[2].imshow(
        io_bias_deg.T, origin='lower', extent=extent,
        cmap='coolwarm', aspect='auto', vmin=vmin, vmax=vmax
    )
    axes[2].set_title('Ideal Observer 2D Shape Bias')
    axes[2].set_xlabel(r'$\Delta$ Color (Distractor - Target) [deg]')
    axes[2].set_ylabel(r'$\Delta$ Shape (Distractor - Target) [visual deg]')
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Shape Bias (visual deg)")

    plt.tight_layout()
    plot_path = "evaluation_plots_gabors_shape_q9_target2.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Plots saved as '{plot_path}'.")
    plt.show()

if __name__ == "__main__":
    main()
