import torch
from odak.learn.perception import MetamerMSELoss
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as tF
from tqdm import tqdm

from lib import (
    gen_metamer,
    get_batch_rgb,
    my_loss_rnn_2d,
)
from models import get_feature_extractor, myConvRNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

metamer_generator = MetamerMSELoss(
    alpha=0.5,
    real_image_width=1,
    real_viewing_distance=1,
    n_pyramid_levels=5,
    n_orientations=4,
    device=device,
)


def make_gabors(
    size: int,
    sigma: float,
    theta: torch.Tensor,
    Lambda: float,
    psi: float,
    gamma: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw a batch of Gabor patches and return both the raw gabor and its Gaussian envelope."""
    s = torch.linspace(-1, 1, size, device=device)
    x, y = torch.meshgrid(s, s, indexing="ij")

    theta = theta.view(*theta.shape, 1, 1)

    x_theta = x * torch.cos(theta) + y * torch.sin(theta)
    y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

    # Compute the envelope and the carrier wave separately
    envelope = torch.exp(
        -0.5 * (x_theta**2 / sigma**2 + y_theta**2 / (sigma / gamma) ** 2)
    )
    carrier = torch.cos(2 * torch.pi / Lambda * x_theta + psi)

    return envelope * carrier, envelope


def make_stimuli(angles, colors):
    # Settings
    gabor_size = 112
    gabor_sigma = 0.4
    gabor_lambda = 0.25
    canvas_size = 224
    background_value = 0.5
    offset_y, offset_x = 56, 56  # 144, 144

    # 1. Generate the 1-channel raw gabor and envelope
    raw_gabor, envelope = make_gabors(
        gabor_size, gabor_sigma, angles, gabor_lambda, 0.0, 1.0, device
    )

    # Expand dims to (Batch, Channel, H, W) -> e.g., (1, 1, 224, 224)
    raw_gabor = raw_gabor.unsqueeze(1)
    envelope = envelope.unsqueeze(1)

    # 2. Pad the 1-channel patch to fill the canvas size
    # F.pad format for the last two dimensions is: (left, right, top, bottom)
    padding = (
        offset_x,
        canvas_size - (offset_x + gabor_size),
        offset_y,
        canvas_size - (offset_y + gabor_size),
    )
    canvas_gabor = F.pad(raw_gabor, padding, value=0.0)
    canvas_alpha = F.pad(envelope, padding, value=0.0)

    # 3. Global Colorization and Blending
    color_rgb = get_batch_rgb(colors, device).view(-1, 3, 1, 1)

    # This handles the coloring inside the patch and the background initialization
    # (Outside the patch, canvas_alpha is 0, so the formula evaluates entirely to `background_value`)
    stimuli = (
        canvas_alpha * ((canvas_gabor + 1.0) / 2.0 * color_rgb)
        + (1 - canvas_alpha) * background_value
    )

    return stimuli


# use existing CNN model (convnext) to do feature extraction
feature_extractor = get_feature_extractor(device)

mymodel = myConvRNN(task="both", rnn_hidden_size=512, output_size=4, tau=0.1)
mymodel.to(device)

# Training parameters
optimizer = torch.optim.Adam(mymodel.parameters(), lr=0.001)
epochs = 7500
N = 20  # batch size
save_path = "2d_conv_metamers_tau_0_1_fix.pth"
checkpoint_every = 250

eps1 = 0.8
eps2 = (1.0 - eps1**2) ** 0.5
C = 0.01

T_prestim = 0.1
T_stim_1 = 0.25
T_stim_2 = 0.25
T_delay = 0.1
T_resp = 0.1
dt = 0.01

loss_ratio = 100.0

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

p = 0.5

for b in (tbar := tqdm(range(epochs))):
    optimizer.zero_grad()

    colors = torch.rand(N, device=device) * 2 * torch.pi
    angles = torch.rand(N, device=device) * 2 * torch.pi

    distractor_colors = torch.rand(N, device=device) * 2 * torch.pi
    distractor_angles = torch.rand(N, device=device) * 2 * torch.pi

    distractor_colors = torch.where(
        torch.rand(N, device=device) < p, colors, distractor_colors
    )
    distractor_angles = torch.where(
        torch.rand(N, device=device) < p, angles, distractor_angles
    )

    # Stimulus generation + frozen feature extraction need no gradients
    with torch.no_grad():
        ground_truth = make_stimuli(angles / 2, colors)
        distractors = make_stimuli(distractor_angles / 2, distractor_colors)

        pre_saccadic = gen_metamer(metamer_generator, distractors, [0.25, 0.75])
        post_saccadic = gen_metamer(metamer_generator, ground_truth, [0.75, 0.75])

        # Normalize
        batch_targets_preprocessed = tF.normalize(ground_truth, mean=mean, std=std)
        batch_targets = feature_extractor(batch_targets_preprocessed)

        batch_features_1 = feature_extractor(
            tF.normalize(pre_saccadic, mean=mean, std=std)
        )
        batch_features_2 = feature_extractor(
            tF.normalize(post_saccadic, mean=mean, std=std)
        )

    # Encode sequence
    encoded_stim_1 = mymodel.encode_stimulus(batch_features_1)
    encoded_stim_2 = mymodel.encode_stimulus(batch_features_2)
    blank = torch.zeros_like(encoded_stim_1)
    proj_stim_1 = mymodel.project_input(encoded_stim_1)
    proj_stim_2 = mymodel.project_input(encoded_stim_2)
    proj_blank = mymodel.project_input(blank)

    hidden = mymodel.init_hidden(N, device)
    eta_tilde = torch.randn_like(hidden)
    outputs = []

    # 1. Prestimulus
    for t in range(prestim_timesteps):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)

    # 2. Stimulus 1
    for t in range(stim_timesteps_1):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(
            hidden, proj_stim_1, eta_tilde * C, return_output=False
        )

    # 3. Stimulus 2
    for t in range(stim_timesteps_2):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(
            hidden, proj_stim_2, eta_tilde * C, return_output=False
        )

    # 4. Delay
    for t in range(delay_timesteps):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=False)

    # 5. Response Phase
    for t in range(resp_timesteps):
        eta_tilde = eps1 * eta_tilde + eps2 * torch.randn_like(hidden)
        hidden, out = mymodel.step(hidden, proj_blank, eta_tilde * C, return_output=True)
        outputs.append(out)

    # POST-PROCESSING
    decisions = torch.stack([o[0] for o in outputs], dim=1)
    reconstructions = torch.stack([o[1] for o in outputs], dim=1)

    # Reconstruction loss
    batch_targets_expanded = batch_targets.unsqueeze(1).expand_as(reconstructions)
    recon_loss = criterion(reconstructions, batch_targets_expanded)

    # Decision loss
    decision_loss = my_loss_rnn_2d(colors, angles, decisions)

    # Total loss
    loss = (recon_loss * loss_ratio) + decision_loss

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

    # periodic checkpoint (overwritten each time) in case the run dies
    if b > 0 and b % checkpoint_every == 0:
        torch.save(mymodel.state_dict(), save_path)


# save model
torch.save(mymodel.state_dict(), save_path)
