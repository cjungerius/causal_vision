import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as tF
from odak.learn.perception.color_conversion import rgb_2_ycrcb, ycrcb_2_rgb
from odak.learn.perception.spatial_steerable_pyramid import pad_image_for_pyramid
from PIL import Image
from skimage.color import lab2rgb
from torch import nn
from torch.special import i0, i1

# metamers


def gen_metamer(metamer_loss, image, gaze):
    """Fixed version of odak's MetamerMSELoss.gen_metamer.

    Two changes from odak:
    1. No torch.manual_seed(0) call, so each call draws fresh noise and the
       global RNG is left alone.
    2. YCrCb channels are zero-centred before the pyramid and shifted back
       afterwards. odak's cropped 5x5 highpass filter (h0) is not zero-sum, so
       the pyramid has a ~1.34% gain on uniform regions. With Cr/Cb encoded
       around 0.5, that gain became a constant magenta cast (Lab a=+2.5,
       b=-2.0 on a grey image) that rotated stimulus hue by up to ~+-12 deg.
       Centring removes the offset; the small gain remains but is hue-neutral.
    """
    ml = metamer_loss.metameric_loss
    image = rgb_2_ycrcb(image) - 0.5  # zero-centre all channels (see docstring)
    image_size = image.size()
    image = pad_image_for_pyramid(image, ml.n_pyramid_levels)

    target_stats = ml.calc_statsmaps(image, gaze=gaze, alpha=ml.alpha)
    target_means = target_stats[::2]
    target_stdevs = target_stats[1::2]

    noise_image = torch.rand_like(image)
    noise_pyramid = ml.pyramid_maker.construct_pyramid(noise_image, ml.n_pyramid_levels)
    input_pyramid = ml.pyramid_maker.construct_pyramid(image, ml.n_pyramid_levels)

    def match_level(input_level, target_mean, target_std):
        level = input_level.clone()
        level -= torch.mean(level)
        input_std = torch.sqrt(torch.mean(level * level))
        input_std = torch.clamp(input_std, min=1e-6)
        level /= input_std
        level *= target_std
        level += target_mean
        return level

    nbands = len(noise_pyramid[0]["b"])
    noise_pyramid[0]["h"] = match_level(
        noise_pyramid[0]["h"], target_means[0], target_stdevs[0]
    )
    for l in range(len(noise_pyramid) - 1):
        for b in range(nbands):
            noise_pyramid[l]["b"][b] = match_level(
                noise_pyramid[l]["b"][b],
                target_means[1 + l * nbands + b],
                target_stdevs[1 + l * nbands + b],
            )
    noise_pyramid[-1]["l"] = input_pyramid[-1]["l"]

    metamer = ml.pyramid_maker.reconstruct_from_pyramid(noise_pyramid)
    metamer = ycrcb_2_rgb(metamer + 0.5)
    # Crop to remove any padding
    return metamer[: image_size[0], : image_size[1], : image_size[2], : image_size[3]]


# preprocessing


def get_images(device=torch.device("cpu")):
    # point to the folder with all the 360 images
    image_locs = [
        os.path.join("shape_stim", f"VCS_{i + 1}_filled.png") for i in range(360)
    ]

    imgs = []

    for path in image_locs:
        img = np.asarray(Image.open(path)).astype(np.float32) / 255.0
        img = img[:, :, 3]
        imgs.append(img)

    imgs = np.stack(imgs, axis=0)  # (N, H, W)

    img_tensor = torch.from_numpy(imgs)
    img_tensor = tF.resize(img_tensor, [224, 224]).to(device)
    return img_tensor


def get_batch_rgb(colors_rad, device=torch.device("cpu")):
    """
    Pure PyTorch drop-in replacement for LAB to RGB conversion.
    Converts hue angles (radians) into sRGB with fixed L=74.0, r=40.0.
    """
    colors_rad = colors_rad.to(device)

    # Fixed LAB parameters
    L = 74.0
    r = 40.0

    # 1. Hue angle to LAB (a, b)
    a = r * torch.cos(colors_rad)
    b = r * torch.sin(colors_rad)

    # 2. LAB to XYZ (Illuminant D65)
    # y is a constant across the batch because L is fixed
    y = (L + 16.0) / 116.0
    x = (a / 500.0) + y
    z = y - (b / 200.0)

    xyz = torch.stack([x, torch.full_like(x, y), z], dim=-1)

    # Inverse f(t) transformation for LAB to XYZ
    threshold = 6.0 / 29.0
    xyz_pow = xyz**3.0
    xyz_lin = (xyz - 4.0 / 29.0) * (108.0 / 841.0)  # Exact fraction for 3*(6/29)^2

    xyz_inv = torch.where(xyz > threshold, xyz_pow, xyz_lin)

    # Standard D65 illuminant values used by skimage
    illuminant = torch.tensor([0.95047, 1.0, 1.08883], dtype=xyz.dtype, device=device)
    xyz_vals = xyz_inv * illuminant

    # 3. XYZ to Linear RGB
    # Standard sRGB transformation matrix
    M = torch.tensor(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=xyz.dtype,
        device=device,
    )

    rgb_lin = torch.matmul(xyz_vals, M.T)

    # 4. Linear RGB to sRGB (Gamma correction)
    # We must clamp min=0.0 before the power function to prevent NaN gradients
    # if a color goes slightly out-of-gamut (negative)
    rgb_lin_clipped = torch.clamp(rgb_lin, min=0.0)

    rgb_srgb_high = 1.055 * (rgb_lin_clipped ** (1.0 / 2.4)) - 0.055
    rgb_srgb_low = 12.92 * rgb_lin

    rgb = torch.where(rgb_lin > 0.0031308, rgb_srgb_high, rgb_srgb_low)

    # 5. Clip final image to standard [0, 1] range
    return torch.clamp(rgb, 0.0, 1.0)


def preprocess(
    batch_images,
    target_colors,
    device=torch.device("cpu"),
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225],
):

    target_colors_rgb = get_batch_rgb(target_colors, device)

    # Coloring: (N, 1, 224, 224) * (N, 3, 1, 1)
    N = batch_images.shape[0]
    batch_inputs = batch_images.unsqueeze(1) * target_colors_rgb.view(N, 3, 1, 1)

    # Normalize
    batch_inputs_preprocessed = tF.normalize(batch_inputs, mean=mean, std=std)
    return batch_inputs_preprocessed


# ideal observer calc


def inv_logit(x):
    return 1 / (1 + torch.exp(-x))


def circular_distance(angle1, angle2):
    """Compute the minimum distance between two angles in radians."""
    delta = (angle1 - angle2) % (2 * torch.pi)
    delta = torch.where(delta >= torch.pi, delta - 2 * torch.pi, delta)
    return delta


def compute_circular_mean(angle1, angle2):
    x = torch.cos(angle1) + torch.cos(angle2)
    y = torch.sin(angle1) + torch.sin(angle2)
    return torch.arctan2(y, x)


def estimate_shared_log_likelihood(x1, x2, kappa):
    """Computes log likelihood of two points sharing a source (Von Mises)."""

    delta_x = torch.abs(x1 - x2)
    delta_x = torch.where(delta_x > torch.pi, 2 * torch.pi - delta_x, delta_x)
    kappa_eff = 2 * kappa * torch.cos(delta_x / 2)

    log_num = torch.log(i0(kappa_eff))
    log_den = torch.log((2 * torch.pi) ** 2 * i0(kappa) ** 2)
    return log_num - log_den


def calc_mixture_circ_mean(w1, kappa_1, kappa_2, mu_1, mu_2):
    """
    Calculates the circular mean of a mixture of 2 Von Mises distributions.
    """

    # Calculate Resultant Lengths (R = I1/I0)
    r1 = i1(kappa_1) / i0(kappa_1)
    r2 = i1(kappa_2) / i0(kappa_2)

    # Form Complex Resultants
    z_mix = w1 * r1 * torch.exp(1j * mu_1) + (1 - w1) * r2 * torch.exp(1j * mu_2)

    return [z_mix.real, z_mix.imag]


def _compute_1d_estimate(t_obs, d_obs, k, p_shared):
    """Helper function to reduce code duplication."""
    mu_shared = compute_circular_mean(t_obs, d_obs) % (2 * torch.pi)
    delta_x = circular_distance(t_obs, d_obs)
    kappa_eff = 2 * k * torch.cos(delta_x / 2)
    return calc_mixture_circ_mean(p_shared, kappa_eff, k, mu_shared, t_obs)


def ideal_observer_1d(t_obs, d_obs, k, p):
    k = torch.as_tensor(k)
    p = torch.as_tensor(p)

    log_lik_shared = estimate_shared_log_likelihood(t_obs, d_obs, k)
    log_lik_indep = torch.log(torch.tensor((1 / (2 * torch.pi)) ** 2))

    log_p1 = torch.log(p) + log_lik_shared
    log_p2 = torch.log(1 - p) + log_lik_indep
    p_shared = inv_logit(log_p1 - log_p2)  # Or torch.sigmoid(log_p1 - log_p2)

    x, y = _compute_1d_estimate(t_obs, d_obs, k, p_shared)
    return torch.stack((x, y), dim=1)


def ideal_observer_2d(t_1, t_2, d_1, d_2, k_1, k_2, probs, device=torch.device("cpu")):
    k_1 = torch.as_tensor(k_1)
    k_2 = torch.as_tensor(k_2)
    probs = torch.as_tensor(probs)  # Ensure probabilities are a tensor

    log_lik_shared_1 = estimate_shared_log_likelihood(t_1, d_1, k_1)
    log_lik_shared_2 = estimate_shared_log_likelihood(t_2, d_2, k_2)
    log_lik_indep = torch.log(
        torch.tensor((1 / (2 * torch.pi)) ** 2, device=device)
    ).repeat(log_lik_shared_1.size())

    # 1. Joint log likelihoods
    log_probs = torch.log(probs)
    c = torch.stack(
        [
            log_probs[0] + log_lik_shared_1 + log_lik_shared_2,
            log_probs[1] + log_lik_shared_1 + log_lik_indep,
            log_probs[2] + log_lik_indep + log_lik_shared_2,
            log_probs[3] + 2 * log_lik_indep,
        ],
        dim=0,
    )

    # 2. Convert to normalized posterior probabilities
    # Softmax safely handles the log-sum-exp trick internally
    post = F.softmax(c, dim=0)

    # 3. Marginalize to find independent sharing probabilities
    p_shared_1 = post[0] + post[1]
    p_shared_2 = post[0] + post[2]

    # 4. Get estimates using the helper function
    x_1, y_1 = _compute_1d_estimate(t_1, d_1, k_1, p_shared_1)
    x_2, y_2 = _compute_1d_estimate(t_2, d_2, k_2, p_shared_2)

    outputs = torch.stack((x_1, y_1, x_2, y_2), dim=1)

    return outputs


# loss functions


def my_loss_spatial(target, outputs):
    # Loss function that computes the mean squared error, with target being the angle in radians
    target_x = torch.cos(target)
    target_y = torch.sin(target)
    output_x = outputs[:, 0]
    output_y = outputs[:, 1]

    x_errors = (output_x - target_x) ** 2
    y_errors = (output_y - target_y) ** 2
    return (x_errors + y_errors).mean()


def my_loss_rnn_spatial(target, outputs):
    # Loss function that computes the mean squared error, with target being the angle in radians
    target_x = torch.cos(target).unsqueeze(-1)
    target_y = torch.sin(target).unsqueeze(-1)
    output_x = outputs[:, :, 0]
    output_y = outputs[:, :, 1]

    x_errors = (output_x - target_x) ** 2
    y_errors = (output_y - target_y) ** 2
    return (x_errors + y_errors).mean()


def my_loss_2d(target_colors, target_shapes, outputs):
    outputs_1 = outputs[:, :2]
    outputs_2 = outputs[:, 2:]
    loss_1 = my_loss_spatial(target_colors, outputs_1)
    loss_2 = my_loss_spatial(target_shapes, outputs_2)
    return loss_1 + loss_2


def my_loss_rnn_2d(target_colors, target_shapes, outputs):
    outputs_1 = outputs[:, :, :2]
    outputs_2 = outputs[:, :, 2:]
    loss_1 = my_loss_rnn_spatial(target_colors, outputs_1)
    loss_2 = my_loss_rnn_spatial(target_shapes, outputs_2)
    return loss_1 + loss_2


_bce_loss = nn.BCEWithLogitsLoss()


def my_loss_rnn_binary(target, outputs):
    targets = target.view(-1, 1, 1).expand_as(outputs)
    return _bce_loss(outputs, targets)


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

    Args:
        size (int): Output height/width in pixels. Grid spans [-1, 1] in both axes.
        sigma (float): Gaussian std along x in grid units. y std is sigma/gamma.
        theta (torch.Tensor): Orientation angle(s) in radians. Can be scalar or any
            shape; treated as batch dims and broadcast over HxW.
        Lambda (float): Wavelength of the sinusoid in grid units
            (e.g., 0.25 ≈ 4 cycles across the width).
        psi (float): Phase offset in radians.
        gamma (float): Spatial aspect ratio. >1 shrinks y (elliptical envelope).

    Returns:
        torch.Tensor: Gabor patch(es) with shape (*theta.shape, size, size).
            Dtype/device follow PyTorch promotion rules between theta and the grid.

    Notes:
        - The grid is created on CPU with default float dtype; pass theta on CPU or
          adapt the function to build the grid on theta.device/dtype.

    Example:
        >>> theta = torch.tensor([0.0, torch.pi/4, torch.pi/2])
        >>> gb = make_gabors(64, 0.4, theta, 0.25, 0.0, 1.0)
        >>> gb.shape
        torch.Size([3, 64, 64])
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
