"""
Feedforward counterpart to main_gabors.py.

"""

import torch
from torch import nn
from tqdm import tqdm
from torch.distributions import VonMises
from torchvision.transforms import functional as tF

from lib import (
    preprocess,
    ideal_observer_2d,
    my_loss_2d,
    get_batch_rgb,
    make_gabors,
)
from models import myConvFF, get_feature_extractor

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# use existing CNN model (convnext) to do feature extraction
feature_extractor = get_feature_extractor(device)

mymodel = myConvFF(task="both", hidden_channels=512, n_hidden_layers=3, output_size=4)
mymodel.to(device)

# Training parameters
optimizer = torch.optim.Adam(mymodel.parameters(), lr=0.001)
N = 64  # batch size (~3.2 GB peak on the 8 GB RTX A1000)
epochs = 2344  # keeps total trials ≈ 150k, matching main_gabors.py

# Generative model parameters — keep in sync with main_gabors.py
k_1 = 5  # color precision
k_2 = 5  # orientation precision (doubled-angle space)
p_1 = 0.5
p_2 = 0.5
q = 0.5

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
ori_noise = VonMises(
    torch.tensor(0.0, device=device), torch.tensor(k_2, device=device)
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

    # Add observation noise directly in continuous space and wrap
    target_colors_obs = (target_colors + color_noise.sample((N,))) % (2 * torch.pi)
    distractor_colors_obs = (distractor_colors + color_noise.sample((N,))) % (2 * torch.pi)
    target_oris_obs = (target_oris + ori_noise.sample((N,))) % (2 * torch.pi)
    distractor_oris_obs = (distractor_oris + ori_noise.sample((N,))) % (2 * torch.pi)

    # Generate raw Gabors [-1, 1], then map to [0, 1] for coloring
    raw_target_obs = make_gabors(gabor_size, gabor_sigma, target_oris_obs / 2, gabor_lambda, 0.0, 1.0, device)
    raw_distractor_obs = make_gabors(gabor_size, gabor_sigma, distractor_oris_obs / 2, gabor_lambda, 0.0, 1.0, device)
    raw_target_true = make_gabors(gabor_size, gabor_sigma, target_oris / 2, gabor_lambda, 0.0, 1.0, device)

    target_images = (raw_target_obs + 1.0) / 2.0
    distractor_images = (raw_distractor_obs + 1.0) / 2.0
    target_true_images = (raw_target_true + 1.0) / 2.0

    with torch.no_grad():
        target_features = feature_extractor(preprocess(target_images, target_colors_obs, device))
        distractor_features = feature_extractor(preprocess(distractor_images, distractor_colors_obs, device))

        # Reconstruction target: features of the noise-free target
        target_colors_rgb = get_batch_rgb(target_colors, device)
        target_true_rgb = target_true_images.unsqueeze(1) * target_colors_rgb.view(N, 3, 1, 1)
        batch_targets = feature_extractor(tF.normalize(target_true_rgb, mean=mean, std=std))

    # Forward pass — distractor in the first slot, target in the second
    # (mirrors the distractor-first, target-second order in main_gabors.py)
    decisions, reconstructions = mymodel(distractor_features, target_features)

    # Losses (single output per trial, so no time dimension)
    recon_loss = criterion(reconstructions, batch_targets)
    decision_loss = my_loss_2d(target_colors, target_oris, decisions)
    loss = (recon_loss * loss_ratio) + decision_loss

    # Ideal-observer baselines (decision loss only), for reference in the log
    with torch.no_grad():
        io_outputs = ideal_observer_2d(
            target_colors_obs, target_oris_obs,
            distractor_colors_obs, distractor_oris_obs,
            k_1, k_2, prob, device,
        )
        no_int_outputs = ideal_observer_2d(
            target_colors_obs, target_oris_obs,
            distractor_colors_obs, distractor_oris_obs,
            k_1, k_2, prob_no_q, device,
        )
        io_loss = my_loss_2d(target_colors, target_oris, io_outputs)
        no_int_loss = my_loss_2d(target_colors, target_oris, no_int_outputs)

    loss.backward()
    optimizer.step()

    tbar.set_description(
        f"Tot: {loss.item():.2f} | Dec: {decision_loss.item():.2f} | Rec: {recon_loss.item():.4f}"
    )

    if b % 100 == 0:
        tqdm.write(
            f"Batch {b} | Tot: {loss.item():.2f} | Dec: {decision_loss.item():.2f} "
            f"| Rec: {recon_loss.item():.4f} | IO dec: {io_loss.item():.2f} "
            f"| No-int dec: {no_int_loss.item():.2f}"
        )


# save model
torch.save(mymodel.state_dict(), "2d_conv_ff_both_gabors_q5_target2.pth")
