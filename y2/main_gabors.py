import torch
from torch import nn
from matplotlib import pyplot as plt
from tqdm import tqdm
from torch.distributions import VonMises
import numpy as np
from torchvision.transforms import functional as tF
import datetime

from lib import (
    preprocess,
    ideal_observer_2d,
    my_loss_2d,
    my_loss_rnn_2d,
    get_batch_rgb,
)
from models import myConvRNN, get_feature_extractor, FeatureToImageDecoder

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

# use existing CNN model (convnext) to do feature extraction
feature_extractor = get_feature_extractor(device)

mymodel = myConvRNN(task="both", rnn_hidden_size=512, output_size=4)
mymodel.to(device)

# Training parameters
optimizer = torch.optim.Adam(mymodel.parameters(), lr=0.001)
N = 32  # batch size (N=50 exceeds 8 GB VRAM on the RTX A1000)
epochs = 4688  # keeps total trials ≈ 3000 * 50 = 150k

eps1 = 0.8
eps2 = (1.0 - eps1**2) ** 0.5
C = 0.01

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
total_timesteps = prestim_timesteps + stim_timesteps_1 + stim_timesteps_2 + delay_timesteps + resp_timesteps

criterion = nn.MSELoss()

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Gabor rendering settings (ConvNeXt uses 224x224)
gabor_size = 224
gabor_sigma = 0.4
gabor_lambda = 0.25

for b in (tbar := tqdm(range(epochs))):
    optimizer.zero_grad()

    # Continuous Angles (Colors: 0 to 2*pi | Shapes: 0 to pi)
    target_colors = torch.rand(N, device=device) * 2 * torch.pi
    distractor_colors = torch.rand(N, device=device) * 2 * torch.pi
    target_shapes = torch.rand(N, device=device) * 2 * torch.pi
    distractor_shapes = torch.rand(N, device=device) * 2 * torch.pi

    class_vector = prob.multinomial(N, replacement=True)

    distractor_colors = torch.where(class_vector < 2, target_colors, distractor_colors)
    distractor_shapes = torch.where(
        (class_vector == 0) | (class_vector == 2),
        target_shapes,
        distractor_shapes,
    )

    # Add Observation noise directly in continuous space and wrap
    target_colors_obs = (target_colors + color_noise.sample((N,))) % (2 * torch.pi)
    distractor_colors_obs = (distractor_colors + color_noise.sample((N,))) % (2 * torch.pi)
    
    # Shapes wrap at pi (180 degrees)
    target_shapes_obs = (target_shapes + shape_noise.sample((N,))) % (2 * torch.pi)
    distractor_shapes_obs = (distractor_shapes + shape_noise.sample((N,))) % (2 * torch.pi)

    # Generate raw Gabors [-1, 1]
    raw_images_1 = make_gabors(gabor_size, gabor_sigma, target_shapes_obs/2, gabor_lambda, 0.0, 1.0, device)
    raw_images_2 = make_gabors(gabor_size, gabor_sigma, distractor_shapes_obs/2, gabor_lambda, 0.0, 1.0, device)
    raw_target_images = make_gabors(gabor_size, gabor_sigma, target_shapes/2, gabor_lambda, 0.0, 1.0, device)

    # Map to [0, 1] for masking colors properly
    batch_images_1 = (raw_images_1 + 1.0) / 2.0
    batch_images_2 = (raw_images_2 + 1.0) / 2.0
    batch_target_images = (raw_target_images + 1.0) / 2.0

    batch_inputs_preprocessed_1 = preprocess(batch_images_1, target_colors_obs, device)
    batch_inputs_preprocessed_2 = preprocess(batch_images_2, distractor_colors_obs, device)

    with torch.no_grad():
        batch_features_1 = feature_extractor(batch_inputs_preprocessed_1)
        batch_features_2 = feature_extractor(batch_inputs_preprocessed_2)

        target_colors_rgb = get_batch_rgb(target_colors, device)

        # Apply target color RGB to the 2D Gabor target
        batch_target_images_rgb = batch_target_images.unsqueeze(1) * target_colors_rgb.view(N, 3, 1, 1)

        # Normalize 
        batch_targets_preprocessed = tF.normalize(batch_target_images_rgb, mean=mean, std=std)
        batch_targets = feature_extractor(batch_targets_preprocessed)

    # Encode sequence — distractor is presented FIRST, target SECOND
    # (batch_features_1 = target, batch_features_2 = distractor)
    encoded_stim_1 = mymodel.encode_stimulus(batch_features_2)
    encoded_stim_2 = mymodel.encode_stimulus(batch_features_1)
    blank = torch.zeros_like(encoded_stim_1)

    hidden = mymodel.init_hidden(N, device)
    eta_tilde = torch.randn_like(hidden)
    outputs = []

    # 1. Prestimulus
    for t in range(prestim_timesteps):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(hidden, blank, eta_tilde * C, return_output=False)

    # 2. Stimulus 1
    for t in range(stim_timesteps_1):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(hidden, encoded_stim_1, eta_tilde * C, return_output=False)

    # 3. Stimulus 2
    for t in range(stim_timesteps_2):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(hidden, encoded_stim_2, eta_tilde * C, return_output=False)

    # 4. Delay
    for t in range(delay_timesteps):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(hidden, blank, eta_tilde * C, return_output=False)

    # 5. Response Phase
    for t in range(resp_timesteps):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden, out = mymodel.step(hidden, blank, eta_tilde * C, return_output=True)
        outputs.append(out)

    # POST-PROCESSING
    decisions = torch.stack([o[0] for o in outputs], dim=1)
    reconstructions = torch.stack([o[1] for o in outputs], dim=1)

    # Reconstruction loss
    batch_targets_expanded = batch_targets.unsqueeze(1).expand_as(reconstructions)
    recon_loss = criterion(reconstructions, batch_targets_expanded)

    # Decision loss
    decision_loss = my_loss_rnn_2d(target_colors, target_shapes, decisions)

    # Total loss
    loss = (recon_loss * loss_ratio) + decision_loss

    # Baseline comparisons
    with torch.no_grad():
        # NOTE: IO now receives radians directly. Ensure ideal_observer_2d accounts for shapes in [0, pi)
        io_outputs = ideal_observer_2d(
            target_colors_obs,
            target_shapes_obs,
            distractor_colors_obs,
            distractor_shapes_obs,
            k_1, k_2, prob, device
        )

        no_int_outputs = ideal_observer_2d(
            target_colors_obs,
            target_shapes_obs,
            distractor_colors_obs,
            distractor_shapes_obs,
            k_1, k_2, prob_no_q, device
        )

        io_shape_angles = torch.atan2(io_outputs[:, 3], io_outputs[:, 2])
        io_color_angles = torch.atan2(io_outputs[:, 1], io_outputs[:, 0])

        # If IO uses sin(2*theta) for shapes, we must halve it. (Standard for 180-deg period).
        # Otherwise, if it just outputs the standard angle, we leave it. Assuming halving here for pi-symmetry:
        io_shape_rad = (io_shape_angles / 2.0) % torch.pi
        
        # 2. Reconstruct the image the IO "sees"
        io_raw_images = make_gabors(gabor_size, gabor_sigma, io_shape_rad, gabor_lambda, 0.0, 1.0, device)
        io_batch_images = (io_raw_images + 1.0) / 2.0

        # Colorize using the IO's color estimate
        io_rgb = get_batch_rgb(io_color_angles, device)
        io_images_rgb = io_batch_images.unsqueeze(1) * io_rgb.view(N, 3, 1, 1)
        io_images_preprocessed = tF.normalize(io_images_rgb, mean=mean, std=std)
        io_features = feature_extractor(io_images_preprocessed)
        
        io_recon_loss = criterion(io_features, batch_targets)

        io_loss = my_loss_2d(target_colors, target_shapes, io_outputs)
        no_int_loss = my_loss_2d(target_colors, target_shapes, no_int_outputs)

    loss.backward()
    optimizer.step()

    # Progress bar text
    tbar.set_description(
        f"Tot: {loss.item():.2f} | Dec: {decision_loss.item():.2f} | Rec: {recon_loss.item():.4f}"
    )

    if b % 100 == 0:
        tqdm.write(
            f"Batch {b} | Tot: {loss.item():.2f} | Dec: {decision_loss.item():.2f} | Rec: {recon_loss.item():.4f}"
        )


# save model
torch.save(mymodel.state_dict(), "2d_conv_rnn_both_gabors_q9_target2.pth")
