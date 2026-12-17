import datetime

import numpy as np
import torch
from matplotlib import pyplot as plt
from models import FeatureToImageDecoder, get_feature_extractor, myConvRNN
from torch import nn
from torch.distributions import VonMises
from torchvision.transforms import functional as tF
from tqdm import tqdm

from lib import (
    get_batch_rgb,
    ideal_observer_2d,
    my_loss_2d,
    my_loss_rnn_2d,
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
    """Draw one or a batch of Gabor patches.
    theta spans [0, pi).
    """
    sigma_x = sigma
    sigma_y = sigma / gamma

    # Bounding box
    s = torch.linspace(-1, 1, size, device=device)
    (x, y) = torch.meshgrid(s, s, indexing="ij")

    theta = theta.view(*theta.shape, 1, 1)

    # Rotation
    x_theta = x * torch.cos(theta) + y * torch.sin(theta)
    y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

    gb = torch.exp(
        -0.5 * (x_theta**2 / sigma_x**2 + y_theta**2 / sigma_y**2)
    ) * torch.cos(2 * torch.pi / Lambda * x_theta + psi)
    return gb


# Which objective to train: "decision" (report colour + orientation),
# "reconstruction" (decode the target's ConvNeXt features), or "both".
TASK = "decision"
if TASK not in ("decision", "reconstruction", "both"):
    raise ValueError(f"Unknown TASK={TASK!r}; use 'decision', 'reconstruction' or 'both'.")
use_decision = TASK in ("decision", "both")
use_recon = TASK in ("reconstruction", "both")

# Decision-loss target: "gt" trains on the true (cos, sin) of the target
# features; "io" trains on the ideal observer's posterior mean E[(cos, sin) | obs].
# Both give the same expected gradient, but "io" removes the Bayes-error noise
# term, so it tests whether gradient noise keeps the model from reaching the IO.
TARGET = "io"
if TARGET not in ("gt", "io"):
    raise ValueError(f"Unknown TARGET={TARGET!r}; use 'gt' or 'io'.")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

# use existing CNN model (convnext) to do feature extraction
feature_extractor = get_feature_extractor(device)

mymodel = myConvRNN(task=TASK, rnn_hidden_size=512, output_size=4)
mymodel.to(device)

# Training parameters
optimizer = torch.optim.Adam(mymodel.parameters(), lr=0.001)
N = 20  # batch size (jittered timing peaks ~5.5 GB at N=20 on the 8 GB RTX A1000)
epochs = 7500  # keeps total trials = 3000 * 50 = 150k
save_path = f"2d_conv_rnn_{TASK}_gabors_nonoise{'_iotarget' if TARGET == 'io' else ''}.pth"
checkpoint_every = 250  # overwrite save_path with the current weights this often

eps1 = 0.8
eps2 = (1.0 - eps1**2) ** 0.5
C = 0.0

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

loss_ratio = 1 if TASK == 'decision' else 100.0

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
ori_noise = VonMises(torch.tensor(0.0, device=device), torch.tensor(k_2, device=device))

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

# Gabor rendering settings (ConvNeXt uses 224x224)
gabor_size = 224
gabor_sigma = 0.4
gabor_lambda = 0.25

for b in (tbar := tqdm(range(epochs))):
    optimizer.zero_grad()

    # Continuous angles, both 0 to 2*pi. Orientations are in doubled-angle
    # space: halved when drawing the Gabor, so visual orientation spans 0 to pi.
    target_colors = torch.rand(N, device=device) * 2 * torch.pi
    distractor_colors = torch.rand(N, device=device) * 2 * torch.pi
    target_oris = torch.rand(N, device=device) * 2 * torch.pi
    distractor_oris = torch.rand(N, device=device) * 2 * torch.pi

    class_vector = prob.multinomial(N, replacement=True)

    distractor_colors = torch.where(class_vector < 2, target_colors, distractor_colors)
    distractor_oris = torch.where(
        (class_vector == 0) | (class_vector == 2),
        target_oris,
        distractor_oris,
    )

    # Add Observation noise directly in continuous space and wrap
    target_colors_obs = (target_colors + color_noise.sample((N,))) % (2 * torch.pi)
    distractor_colors_obs = (distractor_colors + color_noise.sample((N,))) % (
        2 * torch.pi
    )

    # Orientations wrap at 2*pi in doubled-angle space (= 180 visual degrees)
    target_oris_obs = (target_oris + ori_noise.sample((N,))) % (2 * torch.pi)
    distractor_oris_obs = (distractor_oris + ori_noise.sample((N,))) % (2 * torch.pi)

    # Generate raw Gabors [-1, 1]
    raw_images_1 = make_gabors(
        gabor_size, gabor_sigma, target_oris_obs / 2, gabor_lambda, 0.0, 1.0, device
    )
    raw_images_2 = make_gabors(
        gabor_size, gabor_sigma, distractor_oris_obs / 2, gabor_lambda, 0.0, 1.0, device
    )
    raw_target_images = make_gabors(
        gabor_size, gabor_sigma, target_oris / 2, gabor_lambda, 0.0, 1.0, device
    )

    # Map to [0, 1] for masking colors properly
    batch_images_1 = (raw_images_1 + 1.0) / 2.0
    batch_images_2 = (raw_images_2 + 1.0) / 2.0
    batch_target_images = (raw_target_images + 1.0) / 2.0

    batch_inputs_preprocessed_1 = preprocess(batch_images_1, target_colors_obs, device)
    batch_inputs_preprocessed_2 = preprocess(
        batch_images_2, distractor_colors_obs, device
    )

    with torch.no_grad():
        batch_features_1 = feature_extractor(batch_inputs_preprocessed_1)
        batch_features_2 = feature_extractor(batch_inputs_preprocessed_2)

        # Reconstruction targets (noise-free target Gabor features) are only
        # needed when training the decoder
        if use_recon:
            target_colors_rgb = get_batch_rgb(target_colors, device)

            # Apply target color RGB to the 2D Gabor target
            batch_target_images_rgb = batch_target_images.unsqueeze(
                1
            ) * target_colors_rgb.view(N, 3, 1, 1)

            # Normalize
            batch_targets_preprocessed = tF.normalize(
                batch_target_images_rgb, mean=mean, std=std
            )
            batch_targets = feature_extractor(batch_targets_preprocessed)

    # Encode sequence — distractor is presented FIRST, target SECOND
    # (batch_features_1 = target, batch_features_2 = distractor)
    encoded_stim_1 = mymodel.encode_stimulus(batch_features_2)
    encoded_stim_2 = mymodel.encode_stimulus(batch_features_1)
    blank = torch.zeros_like(encoded_stim_1)

    # -------------------------------------------------------------------------
    # 1. SAMPLE JITTERED EVENT TIMINGS PER TRIAL (as in main_clean.py)
    # -------------------------------------------------------------------------
    # Prestimulus and delay each jitter uniformly over 5-15 timesteps;
    # stimulus and response durations stay fixed.
    t_pre = torch.randint(5, 16, (N,), device=device)
    t_s1_end = t_pre + stim_timesteps_1
    t_s2_end = t_s1_end + stim_timesteps_2
    t_delay = torch.randint(5, 16, (N,), device=device)
    t_resp_start = t_s2_end + t_delay
    t_resp_end = t_resp_start + resp_timesteps
    T_max = int(t_resp_end.max().item())

    # -------------------------------------------------------------------------
    # 2. RUN UNIFIED RECURRENT LOOP
    # -------------------------------------------------------------------------
    hidden = mymodel.init_hidden(N, device)
    eta_tilde = torch.randn_like(hidden)
    # Project each input once; per-step selection then stores no new tensors
    proj_stim_1 = mymodel.project_input(encoded_stim_1)
    proj_stim_2 = mymodel.project_input(encoded_stim_2)
    proj_blank = mymodel.project_input(blank)

    # Only keep states from the earliest response start onwards (saves memory)
    t_keep = int(t_resp_start.min().item())
    hidden_history = []

    for t in range(T_max):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)

        is_stim1 = ((t >= t_pre) & (t < t_s1_end)).view(N, 1, 1, 1)
        is_stim2 = ((t >= t_s1_end) & (t < t_s2_end)).view(N, 1, 1, 1)

        proj_t = torch.where(
            is_stim1, proj_stim_1, torch.where(is_stim2, proj_stim_2, proj_blank)
        )

        hidden = mymodel.step(hidden, proj_t, eta_tilde * C, return_output=False)
        if t >= t_keep:
            hidden_history.append(hidden)

    # -------------------------------------------------------------------------
    # 3. GATHER RESPONSE-WINDOW STATES AND DECODE
    # -------------------------------------------------------------------------
    all_hidden = torch.stack(hidden_history, dim=1)  # (N, T_max - t_keep, C, H, W)
    resp_indices = (t_resp_start - t_keep).unsqueeze(1) + torch.arange(
        resp_timesteps, device=device
    ).unsqueeze(0)
    batch_idx = torch.arange(N, device=device).unsqueeze(1)
    resp_hidden = all_hidden[batch_idx, resp_indices]  # (N, resp, C, H, W)

    # Match the processing inside mymodel.step()
    rates = torch.relu(resp_hidden.reshape(N * resp_timesteps, *resp_hidden.shape[2:]))

    # Ideal observer posterior mean (no learnable parameters). Computed before the
    # loss because TARGET == "io" trains on it directly.
    with torch.no_grad():
        # IO works in the same doubled-angle space as the model (orientations in [0, 2*pi))
        io_outputs = ideal_observer_2d(
            target_colors_obs,
            target_oris_obs,
            distractor_colors_obs,
            distractor_oris_obs,
            k_1,
            k_2,
            prob,
            device,
        )

    # Only the heads that exist for this TASK are run; unused losses stay 0
    zero = torch.zeros((), device=device)
    decision_loss = zero
    recon_loss = zero

    if use_decision:
        decisions = mymodel.decision_head(rates).reshape(N, resp_timesteps, -1)
        # Loss against the ground truth (always logged, comparable to io_loss)
        gt_decision_loss = my_loss_rnn_2d(target_colors, target_oris, decisions)
        if TARGET == "io":
            # Same scaling as my_loss_rnn_2d: squared error summed over the
            # 4 outputs, averaged over trials and response timesteps
            decision_loss = (
                ((decisions - io_outputs.unsqueeze(1)) ** 2).sum(-1).mean()
            )
        else:
            decision_loss = gt_decision_loss

    if use_recon:
        reconstructions = mymodel.decoder(rates)
        reconstructions = reconstructions.reshape(
            N, resp_timesteps, *reconstructions.shape[1:]
        )
        batch_targets_expanded = batch_targets.unsqueeze(1).expand_as(reconstructions)
        recon_loss = criterion(reconstructions, batch_targets_expanded)

    # Total loss
    loss = (recon_loss * loss_ratio) + decision_loss

    # Baseline comparisons
    with torch.no_grad():
        no_int_outputs = ideal_observer_2d(
            target_colors_obs,
            target_oris_obs,
            distractor_colors_obs,
            distractor_oris_obs,
            k_1,
            k_2,
            prob_no_q,
            device,
        )

        io_ori_angles = torch.atan2(io_outputs[:, 3], io_outputs[:, 2])
        io_color_angles = torch.atan2(io_outputs[:, 1], io_outputs[:, 0])

        if use_recon:
            # Halve the IO's doubled-angle estimate to get the visual orientation for drawing
            io_ori_rad = (io_ori_angles / 2.0) % torch.pi

            # 2. Reconstruct the image the IO "sees"
            io_raw_images = make_gabors(
                gabor_size, gabor_sigma, io_ori_rad, gabor_lambda, 0.0, 1.0, device
            )
            io_batch_images = (io_raw_images + 1.0) / 2.0

            # Colorize using the IO's color estimate
            io_rgb = get_batch_rgb(io_color_angles, device)
            io_images_rgb = io_batch_images.unsqueeze(1) * io_rgb.view(N, 3, 1, 1)
            io_images_preprocessed = tF.normalize(io_images_rgb, mean=mean, std=std)
            io_features = feature_extractor(io_images_preprocessed)

            io_recon_loss = criterion(io_features, batch_targets)

        io_loss = my_loss_2d(target_colors, target_oris, io_outputs)
        no_int_loss = my_loss_2d(target_colors, target_oris, no_int_outputs)

    loss.backward()
    optimizer.step()

    # Progress bar text (only show the losses being trained)
    parts = [f"Tot: {loss.item():.2f}"]
    if use_decision:
        parts.append(f"Dec: {decision_loss.item():.2f}")
        if TARGET == "io":
            # GT loss of the model vs. the IO; the gap is the distance to the IO
            parts.append(f"GT: {gt_decision_loss.item():.3f} (IO {io_loss.item():.3f})")
    if use_recon:
        parts.append(f"Rec: {recon_loss.item():.4f}")
    status = " | ".join(parts)
    tbar.set_description(status)

    if b % 100 == 0:
        tqdm.write(f"Batch {b} | {status}")

    # periodic checkpoint (overwritten each time) in case the run dies
    if b > 0 and b % checkpoint_every == 0:
        torch.save(mymodel.state_dict(), save_path)


# save model
torch.save(mymodel.state_dict(), save_path)
