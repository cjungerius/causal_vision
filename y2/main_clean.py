from lib import (
    get_images,
    preprocess,
    ideal_observer_2d,
    my_loss_2d,
    my_loss_rnn_2d,
    get_batch_rgb,
)
from models import myConvRNN, get_feature_extractor, FeatureToImageDecoder
import torch
from torch import nn
from matplotlib import pyplot as plt
from tqdm import tqdm
from torch.distributions import VonMises
import numpy as np
from torchvision.transforms import functional as tF
import datetime

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# preload images as tensor
img_tensor = get_images(device)

# use existing CNN model (convnext) to do feature extraction
feature_extractor = get_feature_extractor(device)

# FIX: Set task to "both" to get decisions AND reconstructions!
mymodel = myConvRNN(task="both", rnn_hidden_size=512, output_size=4)
mymodel.to(device)

# what are the training parameters?
optimizer = torch.optim.Adam(mymodel.parameters(), lr=0.001)
epochs = 5000
N = 50  # batch size

eps1 = 0.8
eps2 = (1.0 - eps1**2) ** 0.5
C = 0.01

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

loss_ratio = 100.0

r = (p_1 * (1.0 - p_1) * p_2 * (1.0 - p_2)) ** 0.5
if r > 0:
    q_min = -min(p_1 * p_2, (1.0 - p_1) * (1.0 - p_2)) / r
    q_max = min(p_1 * (1.0 - p_2), (1.0 - p_1) * p_2) / r
    if not (q_min <= q <= q_max):
        raise ValueError(
            f"Invalid q={q} for ps={[p_1, p_2]}. Range: [{q_min:.4f}, {q_max:.4f}]"
        )

# get state probs
prob = torch.tensor(
    [
        p_1 * p_2 + q * r,
        p_1 * (1.0 - p_2) - q * r,
        (1.0 - p_1) * p_2 - q * r,
        (1.0 - p_1) * (1.0 - p_2) + q * r,
    ],
    device=device,
)

prob_no_q = torch.tensor(
    [
        p_1 * p_2,
        p_1 * (1.0 - p_2),
        (1.0 - p_1) * p_2,
        (1.0 - p_1) * (1.0 - p_2),
    ],
    device=device,
)

color_noise = VonMises(
    torch.tensor(0.0, device=device), torch.tensor(k_1, device=device)
)
shape_noise = VonMises(
    torch.tensor(0.0, device=device), torch.tensor(k_2, device=device)
)

prestim_timesteps = int(T_prestim / dt)
stim_timesteps_1 = int(T_stim_1 / dt)
stim_timesteps_2 = int(T_stim_2 / dt)
delay_timesteps = int(T_delay / dt)
resp_timesteps = int(T_resp / dt)
total_timesteps = (
    prestim_timesteps
    + stim_timesteps_1
    + stim_timesteps_2
    + delay_timesteps
    + resp_timesteps
)

criterion = nn.MSELoss()

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

for b in (tbar := tqdm(range(epochs))):
    optimizer.zero_grad()

    target_colors = torch.rand(N, device=device) * 2 * torch.pi
    distractor_colors = torch.rand(N, device=device) * 2 * torch.pi
    target_shapes_idx = torch.randint(0, 360, (N,), device=device)
    distractor_shapes_idx = torch.randint(0, 360, (N,), device=device)

    class_vector = prob.multinomial(N, replacement=True)

    distractor_colors = torch.where(class_vector < 2, target_colors, distractor_colors)
    distractor_shapes_idx = torch.where(
        (class_vector == 0) | (class_vector == 2),
        target_shapes_idx,
        distractor_shapes_idx,
    )

    target_shapes = torch.deg2rad(target_shapes_idx.float())
    distractor_shapes = torch.deg2rad(distractor_shapes_idx.float())

    target_colors_obs = (target_colors + color_noise.sample((N,))) % (2 * torch.pi)
    distractor_colors_obs = (distractor_colors + color_noise.sample((N,))) % (
        2 * torch.pi
    )

    t_shape_noise_deg = torch.rad2deg(shape_noise.sample((N,)))
    d_shape_noise_deg = torch.rad2deg(shape_noise.sample((N,)))

    target_shapes_obs = torch.round(target_shapes_idx + t_shape_noise_deg).long() % 360
    distractor_shapes_obs = (
        torch.round(distractor_shapes_idx + d_shape_noise_deg).long() % 360
    )

    batch_images_1 = img_tensor[target_shapes_obs]
    batch_images_2 = img_tensor[distractor_shapes_obs]

    batch_inputs_preprocessed_1 = preprocess(batch_images_1, target_colors_obs, device)
    batch_inputs_preprocessed_2 = preprocess(
        batch_images_2, distractor_colors_obs, device
    )

    batch_target_images = img_tensor[target_shapes_idx]

    with torch.no_grad():
        batch_features_1 = feature_extractor(batch_inputs_preprocessed_1)
        batch_features_2 = feature_extractor(batch_inputs_preprocessed_2)

        target_colors_rgb = get_batch_rgb(target_colors, device)

        # unprocessed images - we can use these for visualization comparison too!
        batch_target_images = batch_target_images.unsqueeze(1) * target_colors_rgb.view(
            N, 3, 1, 1
        )

        # Normalize
        batch_targets_preprocessed = tF.normalize(
            batch_target_images, mean=mean, std=std
        )
        batch_targets = feature_extractor(batch_targets_preprocessed)

    
    # ... feature extraction ...
    encoded_stim_1 = mymodel.encode_stimulus(batch_features_1)
    encoded_stim_2 = mymodel.encode_stimulus(batch_features_2)
    blank = torch.zeros_like(encoded_stim_1)
    proj_stim_1 = mymodel.project_input(encoded_stim_1)
    proj_stim_2 = mymodel.project_input(encoded_stim_2)
    proj_blank = mymodel.project_input(blank)
    
    # -------------------------------------------------------------------------
    # 1. SAMPLE JITTERED EVENT TIMINGS PER TRIAL
    # -------------------------------------------------------------------------
    
    # Prestimulus jitter: 5-15 timesteps
    t_pre = torch.randint(5, 16, (N,), device=device)
    
    t_s1_end = t_pre + stim_timesteps_1
    t_s2_end = t_s1_end + stim_timesteps_2
    
    # Delay jitter: 5-15 timesteps
    t_delay = torch.randint(5, 16, (N,), device=device)
    
    t_resp_start = t_s2_end + t_delay
    t_resp_end = t_resp_start + resp_timesteps
    
    T_max = int(t_resp_end.max().item())
    
    # -------------------------------------------------------------------------
    # 2. RUN UNIFIED RECURRENT LOOP
    # -------------------------------------------------------------------------
    
    hidden = mymodel.init_hidden(N, device)
    eta_tilde = torch.randn_like(hidden)
    
    hidden_history = []
    
    for t in range(T_max):
    
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
    
        is_stim1 = (
            (t >= t_pre) & (t < t_s1_end)
        ).view(N, 1, 1, 1)
    
        is_stim2 = (
            (t >= t_s1_end) & (t < t_s2_end)
        ).view(N, 1, 1, 1)
    
        stim_t = torch.where(
            is_stim1,
            proj_stim_1,
            torch.where(is_stim2, proj_stim_2, proj_blank)
        )
    
        hidden = mymodel.step(
            hidden,
            stim_t,
            eta_tilde * C,
            return_output=False
        )
    
        hidden_history.append(hidden)
    
    # -------------------------------------------------------------------------
    # 3. GATHER RESPONSE STATES
    # -------------------------------------------------------------------------
    
    all_hidden = torch.stack(hidden_history, dim=1)
    
    resp_offsets = torch.arange(resp_timesteps, device=device)
    
    resp_indices = (
        t_resp_start.unsqueeze(1) + resp_offsets.unsqueeze(0)
    )
    
    batch_idx = torch.arange(N, device=device).unsqueeze(1)
    
    resp_hidden = all_hidden[batch_idx, resp_indices]
    
    # -------------------------------------------------------------------------
    # 4. DECODE RESPONSE STATES
    # -------------------------------------------------------------------------
    
    flat_hidden = resp_hidden.reshape(
        N * resp_timesteps,
        *resp_hidden.shape[2:]
    )
    
    # Match the processing inside mymodel.step()
    rates = torch.relu(flat_hidden)
    
    decisions = mymodel.decision_head(rates)
    
    decisions = decisions.reshape(
        N, resp_timesteps, -1
    )
    
    reconstructions = mymodel.decoder(rates)
    
    reconstructions = reconstructions.reshape(
        N, resp_timesteps, *reconstructions.shape[1:]
    )


    # ---------------------------------------------------------
    # LOSSES
    # ---------------------------------------------------------
    # Reconstruction loss
    batch_targets_expanded = batch_targets.unsqueeze(1).expand_as(reconstructions)
    recon_loss = criterion(reconstructions, batch_targets_expanded)

    # Decision loss
    decision_loss = my_loss_rnn_2d(target_colors, target_shapes, decisions)

    # Combine and update
    loss = (recon_loss * loss_ratio) + decision_loss

    # Baseline comparisons
    with torch.no_grad():
        obs_loss = criterion(batch_features_1, batch_targets)

        io_outputs = ideal_observer_2d(
            target_colors_obs,
            torch.deg2rad(target_shapes_obs.float()),
            distractor_colors_obs,
            torch.deg2rad(distractor_shapes_obs.float()),
            k_1,
            k_2,
            prob,
            device,
        )

        no_int_outputs = ideal_observer_2d(
            target_colors_obs,
            torch.deg2rad(target_shapes_obs.float()),
            distractor_colors_obs,
            torch.deg2rad(distractor_shapes_obs.float()),
            k_1,
            k_2,
            prob_no_q,
            device,
        )

        # 1. Get the angles from the IO (extracting indices 2 and 3 for shape)
        io_shape_angles = torch.atan2(io_outputs[:, 3], io_outputs[:, 2])
        io_color_angles = torch.atan2(io_outputs[:, 1], io_outputs[:, 0])

        # 2. Reconstruct the image the IO "sees" (using your preprocess logic in reverse)
        # Convert angles back to shapes (0-359) and then fetch images
        io_shape_idx = (torch.rad2deg(io_shape_angles).long()) % 360
        io_batch_images = img_tensor[io_shape_idx]

        # Colorize using the IO's color estimate
        io_rgb = get_batch_rgb(io_color_angles, device)
        io_images = io_batch_images.unsqueeze(1) * io_rgb.view(N, 3, 1, 1)
        io_images_preprocessed = tF.normalize(io_images, mean=mean, std=std)
        io_features = feature_extractor(io_images_preprocessed)
        io_recon_loss = criterion(io_features, batch_targets)

        io_loss = my_loss_2d(target_colors, target_shapes, io_outputs)
        no_int_loss = my_loss_2d(target_colors, target_shapes, no_int_outputs)

    loss.backward()
    optimizer.step()

    # Richer progress bar
    tbar.set_description(
        f"Tot: {loss.item():.2f} | Dec: {decision_loss.item():.2f} | Rec: {recon_loss.item():.4f}"
    )

    if b % 100 == 0:
        tqdm.write(
            f"Batch {b} | Tot: {loss.item():.2f} | Dec: {decision_loss.item():.2f} | Rec: {recon_loss.item():.4f}"
        )


# save model
torch.save(mymodel.state_dict(), "2d_conv_rnn_both_161126.pth")
