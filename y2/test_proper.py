import torch
from torch.utils.data import TensorDataset, DataLoader
from matplotlib import pyplot as plt
import numpy as np
from tqdm import tqdm
import json  # Added for export

from lib import (
    get_images,
    preprocess,
    ideal_observer_2d,
    get_batch_rgb,
)
from models import myConvRNN, get_feature_extractor

def angle_diff(a, b):
    """Computes the shortest angular difference (a - b) wrapped to [-pi, pi]."""
    return (a - b + torch.pi) % (2 * torch.pi) - torch.pi

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # preload images as tensor
    img_tensor = get_images(device)

    # use existing CNN model (convnext) to do feature extraction
    feature_extractor = get_feature_extractor(device)
    feature_extractor.eval()

    # FIX: Set task to "both" to get decisions AND reconstructions!
    mymodel = myConvRNN(task="both", rnn_hidden_size=512, output_size=4)
    
    # Load your trained weights here if available
    try:
        mymodel.load_state_dict(torch.load("2d_conv_rnn_both_161126.pth", map_location=device))
        print("Successfully loaded '2d_conv_rnn_both.pth'.")
    except FileNotFoundError:
        print("Warning: '2d_conv_rnn_both.pth' not found, running with untrained weights.")
    
    mymodel.to(device)
    mymodel.eval() # Ensure evaluation mode

    # ---------------------------------------------------------
    # PARAMETERS
    # ---------------------------------------------------------
    batch_size = 64

    # We set internal RNN noise multiplier to 0 for a purely deterministic evaluation
    C = 0.0
    eps1 = 0.8
    eps2 = (1.0 - eps1**2) ** 0.5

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
    q = 0.8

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

    # ---------------------------------------------------------
    # BUILD DETERMINISTIC GRID
    # ---------------------------------------------------------
    print("Generating deterministic test grid...")
    n_c = 64 # Grid resolution for color
    n_s = 64 # Grid resolution for shape

    delta_c_vals = torch.linspace(-torch.pi, torch.pi, n_c)
    delta_s_vals = torch.linspace(-180, 180, n_s) # degrees

    # To marginalize/average over the specific target location correctly,
    # we simulate N different absolute target baseline features.
    n_targets = 4
    abs_targets_c = torch.linspace(0, 2*np.pi, n_targets+1)[:-1]
    abs_targets_s = torch.linspace(0, 360, n_targets+1)[:-1].long()

    all_target_c, all_dist_c = [], []
    all_target_s, all_dist_s = [], []

    for dc in delta_c_vals:
        for ds in delta_s_vals:
            for tc, ts in zip(abs_targets_c, abs_targets_s):
                all_target_c.append(tc.item())
                all_dist_c.append((tc.item() + dc.item()) % (2*np.pi))
                all_target_s.append(ts.item())
                all_dist_s.append(int(ts.item() + ds.item()) % 360)

    dataset = TensorDataset(
        torch.tensor(all_target_c, dtype=torch.float32),
        torch.tensor(all_dist_c, dtype=torch.float32),
        torch.tensor(all_target_s, dtype=torch.long),
        torch.tensor(all_dist_s, dtype=torch.long)
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model_errors = []
    io_errors = []
    
    # List to hold dictionaries for JSON export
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

            batch_images_1 = img_tensor[batch_ts]
            batch_images_2 = img_tensor[batch_ds]

            batch_inputs_preprocessed_1 = preprocess(batch_images_1, batch_tc, device)
            batch_inputs_preprocessed_2 = preprocess(batch_images_2, batch_dc, device)

            batch_features_1 = feature_extractor(batch_inputs_preprocessed_1)
            batch_features_2 = feature_extractor(batch_inputs_preprocessed_2)

            encoded_stim_1 = mymodel.encode_stimulus(batch_features_1)
            encoded_stim_2 = mymodel.encode_stimulus(batch_features_2)
            blank = torch.zeros_like(encoded_stim_1)
            proj_stim_1 = mymodel.project_input(encoded_stim_1)
            proj_stim_2 = mymodel.project_input(encoded_stim_2)
            proj_blank = mymodel.project_input(blank)

            hidden = mymodel.init_hidden(N_batch, device)
            eta_tilde = torch.randn_like(hidden)
            outputs = []

            # 1. Prestimulus
            for t in range(prestim_timesteps):
                eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
                hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)

            # 2. Stimulus 1
            for t in range(stim_timesteps_1):
                eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
                hidden = mymodel.step(hidden, proj_stim_1, eta_tilde * C, return_output=False)

            # 3. Stimulus 2
            for t in range(stim_timesteps_2):
                eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
                hidden = mymodel.step(hidden, proj_stim_2, eta_tilde * C, return_output=False)

            # 4. Delay
            for t in range(delay_timesteps):
                eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
                hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)

            # 5. Response Phase
            for t in range(resp_timesteps):
                eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
                hidden, out = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=True)
                outputs.append(out)

            # -- Extact Model Color -- 
            decisions = torch.stack([o[0] for o in outputs], dim=1)
            mean_decisions = decisions.mean(dim=1)
            model_color_angles = torch.atan2(mean_decisions[:, 1], mean_decisions[:, 0])

            # -- Extract IO Color --
            io_outputs = ideal_observer_2d(
                batch_tc,
                torch.deg2rad(batch_ts.float()),
                batch_dc,
                torch.deg2rad(batch_ds.float()),
                k_1,
                k_2,
                prob,
                device,
            )
            io_color_angles = torch.atan2(io_outputs[:, 1], io_outputs[:, 0])

            # -- Compute Biases (Response - Target) --
            model_err = angle_diff(model_color_angles, batch_tc)
            io_err = angle_diff(io_color_angles, batch_tc)

            model_errors.append(model_err.cpu())
            io_errors.append(io_err.cpu())

            # -- Collect Data for JSON Export --
            tc_list = batch_tc.cpu().tolist()
            dc_list = batch_dc.cpu().tolist()
            ts_list = batch_ts.cpu().tolist()
            ds_list = batch_ds.cpu().tolist()
            m_resp_list = model_color_angles.cpu().tolist()
            io_resp_list = io_color_angles.cpu().tolist()
            m_err_list = model_err.cpu().tolist()
            io_err_list = io_err.cpu().tolist()

            for i in range(N_batch):
                export_data.append({
                    "target_color_rad": tc_list[i],
                    "distractor_color_rad": dc_list[i],
                    "target_shape_deg": ts_list[i],
                    "distractor_shape_deg": ds_list[i],
                    "model_response_rad": m_resp_list[i],
                    "io_response_rad": io_resp_list[i],
                    "model_bias_rad": m_err_list[i],
                    "io_bias_rad": io_err_list[i]
                })

    # ---------------------------------------------------------
    # EXPORT RESULTS
    # ---------------------------------------------------------
    json_path = "evaluation_results_correct_161126.json"
    print(f"Exporting raw results to '{json_path}'...")
    with open(json_path, "w") as f:
        # Using indent=2 makes it human readable, but larger. 
        # Remove indent=2 if the file size is too big.
        json.dump(export_data, f, indent=2)

    # ---------------------------------------------------------
    # PROCESS RESULTS & PLOT
    # ---------------------------------------------------------
    model_errors = torch.cat(model_errors)
    io_errors = torch.cat(io_errors)

    # Reshape back to (n_c, n_s, n_targets)
    model_errors = model_errors.view(n_c, n_s, n_targets)
    io_errors = io_errors.view(n_c, n_s, n_targets)

    # Average over absolute target baseline features
    model_bias_rad = model_errors.mean(dim=2)
    io_bias_rad = io_errors.mean(dim=2)

    # Convert radians to degrees for plotting
    model_bias_deg = torch.rad2deg(model_bias_rad)
    io_bias_deg = torch.rad2deg(io_bias_rad)
    delta_c_deg = torch.rad2deg(delta_c_vals).numpy()
    delta_s_deg = delta_s_vals.numpy()

    print("Generating plots...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 1. 1D Line Plot: Bias vs Delta Color (Marginalized / Averaged over Delta Shape)
    model_bias_1d = model_bias_deg.mean(dim=1).numpy()
    io_bias_1d = io_bias_deg.mean(dim=1).numpy()

    axes[0].plot(delta_c_deg, model_bias_1d, label='Model Bias', color='blue', linewidth=2)
    axes[0].plot(delta_c_deg, io_bias_1d, label='Ideal Observer', color='red', linestyle='--', linewidth=2)
    axes[0].axhline(0, color='black', linestyle=':', alpha=0.5)
    axes[0].set_xlabel(r'$\Delta$ Color (Distractor - Target) [deg]')
    axes[0].set_ylabel('Mean Color Bias (Response - Target) [deg]')
    axes[0].set_title(r'1D Color Bias (Averaged over all $\Delta$ shapes)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([-180, 180])

    # Plot Configuration for 2D Heatmaps
    extent = [-180, 180, -180, 180] # [x_min, x_max, y_min, y_max] -> [dc, ds]
    vmin = min(model_bias_deg.min().item(), io_bias_deg.min().item())
    vmax = max(model_bias_deg.max().item(), io_bias_deg.max().item())

    # Ensure color scale is symmetric around 0
    abs_max = max(abs(vmin), abs(vmax))
    vmin, vmax = -abs_max, abs_max

    # 2. 2D Heatmap: Model
    im1 = axes[1].imshow(
        model_bias_deg.T, origin='lower', extent=extent,
        cmap='coolwarm', aspect='auto', vmin=vmin, vmax=vmax
    )
    axes[1].set_title('Model 2D Color Bias')
    axes[1].set_xlabel(r'$\Delta$ Color (Distractor - Target) [deg]')
    axes[1].set_ylabel(r'$\Delta$ Shape (Distractor - Target) [deg]')
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04, label="Bias (deg)")

    # 3. 2D Heatmap: Ideal Observer
    im2 = axes[2].imshow(
        io_bias_deg.T, origin='lower', extent=extent,
        cmap='coolwarm', aspect='auto', vmin=vmin, vmax=vmax
    )
    axes[2].set_title('Ideal Observer 2D Color Bias')
    axes[2].set_xlabel(r'$\Delta$ Color (Distractor - Target) [deg]')
    axes[2].set_ylabel(r'$\Delta$ Shape (Distractor - Target) [deg]')
    fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04, label="Bias (deg)")

    plt.tight_layout()
    plt.savefig("evaluation_plots_correct_161126.png", dpi=300)
    print("Plots saved as 'evaluation_plots.png'.")

if __name__ == "__main__":
    main()
