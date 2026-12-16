"""
Model-based decoding of the reconstruction head.

The reconstruction head is trained with an MSE loss towards the ConvNeXt
features of the noise-free target Gabor, so its output should approximate the
posterior expectation of those features:

    r  ~=  sum_i w_i * phi(c_i, o_i),     w = posterior over a quadrature grid

This module
  1. builds a PCA basis for the template features phi(c, o) on a regular
     (colour x orientation) grid, without ever storing the full feature matrix
     (randomised SVD, streamed in chunks),
  2. projects reconstructions onto that basis and records the energy that
     falls outside it,
  3. fits a parametric posterior w(theta) to each reconstruction, in one of
     two families:
        "io"   - ideal-observer structure: four causal states with component
                 means fixed at the IO locations; free state weights and
                 concentrations
        "free" - four-component mixture of products of von Mises
                 distributions with free means, concentrations and weights
  4. computes the ideal observer's own optimal (posterior-mean) reconstruction
     on the same grid, as a benchmark and as a recovery test,
  5. summarises any grid posterior by its circular mean and resultant length.

Conventions follow main_gabors.py / test_gabors.py: colour is hue angle in
[0, 2pi); orientation is in doubled-angle space [0, 2pi) (halve for visual
orientation).
"""

import math

import torch
from torchvision.transforms import functional as tF

from lib import get_batch_rgb, make_gabors

TWO_PI = 2 * math.pi
IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD = [0.229, 0.224, 0.225]


# -----------------------------------------------------------------------------
# Templates
# -----------------------------------------------------------------------------


def make_target_features(
    colors,
    oris,
    feature_extractor,
    gabor_size=224,
    gabor_sigma=0.4,
    gabor_lambda=0.25,
):
    """ConvNeXt features of noise-free coloured Gabors.

    Identical recipe to `batch_targets` in main_gabors.py, so the templates
    live in exactly the space the reconstruction head was trained on.
    colors, oris: (N,) tensors; oris in doubled-angle space.
    """
    device = colors.device
    g = make_gabors(gabor_size, gabor_sigma, oris / 2, gabor_lambda, 0.0, 1.0, device)
    g = (g + 1.0) / 2.0
    rgb = get_batch_rgb(colors, device)
    img = g.unsqueeze(1) * rgb.view(-1, 3, 1, 1)
    img = tF.normalize(img, mean=IMNET_MEAN, std=IMNET_STD)
    return feature_extractor(img)


def make_grid(n_grid, device):
    """Regular quadrature grid on the torus. Returns flat (K,) colour, orientation."""
    a = torch.arange(n_grid, device=device, dtype=torch.float32) * (TWO_PI / n_grid)
    gc, go = torch.meshgrid(a, a, indexing="ij")
    return gc.reshape(-1), go.reshape(-1)


@torch.no_grad()
def _stream(feature_extractor, grid_c, grid_o, chunk):
    """Yield (slice, flattened float32 features) for the grid, chunk by chunk."""
    K = grid_c.numel()
    for s in range(0, K, chunk):
        sl = slice(s, min(s + chunk, K))
        f = make_target_features(grid_c[sl], grid_o[sl], feature_extractor)
        yield sl, f.flatten(1).float()


# -----------------------------------------------------------------------------
# PCA basis
# -----------------------------------------------------------------------------


class TemplateBasis:
    """PCA basis of the template features on a quadrature grid.

    Attributes
        grid_c, grid_o : (K,)    grid colours / orientations
        mu             : (D,)    template mean
        V              : (k, D)  principal axes (rows orthonormal)
        S              : (k,)    singular values
        Z              : (K, k)  template scores, (phi_i - mu) @ V.T
        explained      : float   fraction of template variance retained
    """

    def __init__(self, grid_c, grid_o, mu, V, S, Z, explained, feat_shape):
        self.grid_c, self.grid_o = grid_c, grid_o
        self.mu, self.V, self.S, self.Z = mu, V, S, Z
        self.explained = explained
        self.feat_shape = feat_shape

    @classmethod
    @torch.no_grad()
    def build(
        cls,
        feature_extractor,
        n_grid=72,
        k=384,
        oversample=32,
        n_power=2,
        chunk=64,
        device=torch.device("cpu"),
        seed=0,
        verbose=True,
    ):
        """Randomised SVD of the centred template matrix, streamed over the grid.

        Every pass re-renders the grid in chunks, so memory is O(D * (k + p))
        rather than O(K * D). Number of passes = 3 + 2 * n_power.
        """
        log = print if verbose else (lambda *a, **kw: None)
        grid_c, grid_o = make_grid(n_grid, device)
        K = grid_c.numel()
        l = k + oversample

        def stream():
            return _stream(feature_extractor, grid_c, grid_o, chunk)

        # Pass 1: mean and total energy
        mu, sumsq, feat_shape = None, 0.0, None
        for sl, F in stream():
            if mu is None:
                feat_shape = tuple(
                    make_target_features(grid_c[:1], grid_o[:1], feature_extractor).shape[1:]
                )
                mu = torch.zeros(F.shape[1], device=device)
            mu += F.sum(0)
            sumsq += (F**2).sum().item()
        mu /= K
        total_var = sumsq - K * (mu**2).sum().item()
        D = mu.numel()
        log(f"[basis] K={K} templates, D={D} features, l={l}")

        # Pass 2: range finder Y = Phi_c @ Omega
        gen = torch.Generator(device=device).manual_seed(seed)
        Omega = torch.randn(D, l, device=device, generator=gen)
        Y = torch.empty(K, l, device=device)
        for sl, F in stream():
            Y[sl] = (F - mu) @ Omega
        del Omega

        # Subspace (power) iterations: Y <- Phi_c (Phi_c^T Q)
        for it in range(n_power):
            Q, _ = torch.linalg.qr(Y)
            W = torch.zeros(D, l, device=device)
            for sl, F in stream():
                W += (F - mu).T @ Q[sl]
            W, _ = torch.linalg.qr(W)
            for sl, F in stream():
                Y[sl] = (F - mu) @ W
            del W
            log(f"[basis] power iteration {it + 1}/{n_power} done")

        # Final pass: B = Q^T Phi_c, then SVD of the small matrix
        Q, _ = torch.linalg.qr(Y)
        B = torch.zeros(l, D, device=device)
        for sl, F in stream():
            B += Q[sl].T @ (F - mu)
        Ub, S, Vt = torch.linalg.svd(B, full_matrices=False)
        del B

        V = Vt[:k].contiguous()
        S = S[:k]
        Z = (Q @ Ub[:, :k]) * S  # (K, k) = Phi_c @ V.T
        explained = float((S**2).sum().item() / total_var)
        log(f"[basis] k={k}: {100 * explained:.3f}% of template variance retained")
        return cls(grid_c, grid_o, mu, V, S, Z, explained, feat_shape)

    # -- persistence ---------------------------------------------------------
    def save(self, path):
        torch.save(
            {
                "grid_c": self.grid_c.cpu(),
                "grid_o": self.grid_o.cpu(),
                "mu": self.mu.cpu(),
                "V": self.V.cpu(),
                "S": self.S.cpu(),
                "Z": self.Z.cpu(),
                "explained": self.explained,
                "feat_shape": self.feat_shape,
            },
            path,
        )

    @classmethod
    def load(cls, path, device=torch.device("cpu")):
        d = torch.load(path, map_location=device)
        return cls(
            d["grid_c"].to(device),
            d["grid_o"].to(device),
            d["mu"].to(device),
            d["V"].to(device),
            d["S"].to(device),
            d["Z"].to(device),
            d["explained"],
            d["feat_shape"],
        )

    # -- projection ----------------------------------------------------------
    @torch.no_grad()
    def project(self, feats):
        """Project feature maps (N, C, H, W) or (N, D) onto the basis.

        Returns
            z         : (N, k) scores
            out_energy: (N,)   ||r - mu||^2 - ||z||^2, energy outside the subspace
            energy    : (N,)   ||r - mu||^2
        """
        r = feats.flatten(1).float() - self.mu
        z = r @ self.V.T
        energy = (r**2).sum(1)
        out_energy = energy - (z**2).sum(1)
        return z, out_energy, energy


@torch.no_grad()
def validate_basis(
    basis, feature_extractor, n=256, chunk=32, device=torch.device("cpu"), seed=1
):
    """Relative projection error for off-grid single stimuli and 50/50 mixtures.

    Mixtures pair each stimulus with one at least 90 deg away (in each feature's
    own space) so the bimodal case is tested. Stimuli are rendered in chunks to
    bound GPU memory. Returns mean / max relative out-of-subspace energy for
    both cases.
    """
    g = torch.Generator(device=device).manual_seed(seed)
    c1 = torch.rand(n, device=device, generator=g) * TWO_PI
    o1 = torch.rand(n, device=device, generator=g) * TWO_PI
    c2 = (c1 + math.pi / 2 + torch.rand(n, device=device, generator=g) * math.pi) % TWO_PI
    o2 = (o1 + math.pi / 2 + torch.rand(n, device=device, generator=g) * math.pi) % TWO_PI
    rel = {"single": [], "mixture": []}
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        f1 = make_target_features(c1[sl], o1[sl], feature_extractor)
        f2 = make_target_features(c2[sl], o2[sl], feature_extractor)
        for name, f in [("single", f1), ("mixture", 0.5 * (f1 + f2))]:
            _, oe, e = basis.project(f)
            rel[name].append((oe / e).cpu())
    out = {}
    for name, chunks in rel.items():
        r = torch.cat(chunks)
        out[name] = {"mean_rel_err": r.mean().item(), "max_rel_err": r.max().item()}
    return out


# -----------------------------------------------------------------------------
# Posterior families on the grid
# -----------------------------------------------------------------------------


def _soft_cap(log_k, log_kmax):
    """Smoothly cap log-concentration at log_kmax (keeps gradients, unlike clamp)."""
    return log_kmax - torch.nn.functional.softplus(log_kmax - log_k)


def _vm_logpdf(x, mu, kappa):
    # log I0(k) = log(i0e(k)) + k  (stable for large kappa)
    return kappa * torch.cos(x - mu) - (
        math.log(TWO_PI) + torch.log(torch.special.i0e(kappa)) + kappa
    )


def mixture_grid_weights(log_pi, mu_c, mu_o, k_c, k_o, grid_c, grid_o):
    """Grid weights for a mixture of products of von Mises distributions.

    All parameters are (N, M) for N trials and M components; log_pi need not
    be normalised. Returns (N, K) weights that sum to 1 over the grid
    (quadrature with equal cell areas).
    """
    gc = grid_c.view(1, 1, -1)
    go = grid_o.view(1, 1, -1)
    lp = torch.log_softmax(log_pi, dim=1).unsqueeze(-1)
    logw = lp + _vm_logpdf(gc, mu_c.unsqueeze(-1), k_c.unsqueeze(-1)) + _vm_logpdf(
        go, mu_o.unsqueeze(-1), k_o.unsqueeze(-1)
    )
    logw = torch.logsumexp(logw, dim=1)  # (N, K)
    return torch.softmax(logw, dim=1)


def _circ_mean(a, b):
    return torch.atan2(torch.sin(a) + torch.sin(b), torch.cos(a) + torch.cos(b)) % TWO_PI


def _abs_circ_dist(a, b):
    d = torch.remainder(a - b, TWO_PI)
    return torch.minimum(d, TWO_PI - d)


def io_component_means(t_c, t_o, d_c, d_o):
    """Component means of the IO posterior for the four causal states.

    State order matches lib.ideal_observer_2d:
        0: colour shared,   orientation shared
        1: colour shared,   orientation independent
        2: colour independent, orientation shared
        3: colour independent, orientation independent
    'Shared' -> circular mean of target and distractor; 'independent' -> target.
    Returns mu_c, mu_o of shape (N, 4).
    """
    sc, so = _circ_mean(t_c, d_c), _circ_mean(t_o, d_o)
    mu_c = torch.stack([sc, sc, t_c, t_c], dim=1)
    mu_o = torch.stack([so, t_o, so, t_o], dim=1)
    return mu_c, mu_o


def io_posterior_params(t_c, t_o, d_c, d_o, k_1, k_2, probs):
    """Full IO posterior over the target (c, o) as a four-state mixture.

    Mirrors lib.ideal_observer_2d (k_1: colour, k_2: orientation), but returns
    the joint posterior rather than its marginal circular means.
    """
    device = t_c.device
    k_1 = torch.as_tensor(k_1, dtype=torch.float32, device=device)
    k_2 = torch.as_tensor(k_2, dtype=torch.float32, device=device)
    probs = torch.as_tensor(probs, dtype=torch.float32, device=device)

    def shared_loglik(x1, x2, k):
        keff = 2 * k * torch.cos(_abs_circ_dist(x1, x2) / 2)
        log_i0 = lambda v: torch.log(torch.special.i0e(v)) + v
        return log_i0(keff) - (2 * math.log(TWO_PI) + 2 * log_i0(k)), keff

    ll_c, keff_c = shared_loglik(t_c, d_c, k_1)
    ll_o, keff_o = shared_loglik(t_o, d_o, k_2)
    ll_ind = torch.full_like(ll_c, -2 * math.log(TWO_PI))
    lp = torch.log(probs)
    log_post = torch.stack(
        [lp[0] + ll_c + ll_o, lp[1] + ll_c + ll_ind, lp[2] + ll_ind + ll_o, lp[3] + 2 * ll_ind],
        dim=1,
    )
    mu_c, mu_o = io_component_means(t_c, t_o, d_c, d_o)
    kc = torch.stack([keff_c, keff_c, k_1.expand_as(keff_c), k_1.expand_as(keff_c)], dim=1)
    ko = torch.stack([keff_o, k_2.expand_as(keff_o), keff_o, k_2.expand_as(keff_o)], dim=1)
    return {"log_pi": log_post, "mu_c": mu_c, "mu_o": mu_o, "k_c": kc, "k_o": ko}


@torch.no_grad()
def io_optimal_reconstruction(
    basis, t_c, t_o, d_c, d_o, k_1, k_2, probs, batch=1024, keep_w=False
):
    """IO's MSE-optimal reconstruction in PCA scores: Z^T w_IO.

    Use this, not the features of the IO point estimate, as the reconstruction
    benchmark. Processed in batches; grid weights are only kept (on CPU) if
    keep_w=True, since N x K weights are ~1 GB for the full test grid.

    Returns (z_io (N, k), summary dict as from circular_summary, w_io or None).
    """
    zs, summ, ws = [], {}, []
    for s in range(0, t_c.shape[0], batch):
        sl = slice(s, s + batch)
        p = io_posterior_params(t_c[sl], t_o[sl], d_c[sl], d_o[sl], k_1, k_2, probs)
        w = mixture_grid_weights(**p, grid_c=basis.grid_c, grid_o=basis.grid_o)
        zs.append(w @ basis.Z)
        for key, v in circular_summary(w, basis).items():
            summ.setdefault(key, []).append(v)
        if keep_w:
            ws.append(w.cpu())
    summ = {key: torch.cat(v) for key, v in summ.items()}
    return torch.cat(zs), summ, (torch.cat(ws) if keep_w else None)


# -----------------------------------------------------------------------------
# Fitting
# -----------------------------------------------------------------------------


def fit_posterior(
    basis,
    z,
    t_c,
    t_o,
    d_c,
    d_o,
    family="io",
    steps=600,
    lr=0.05,
    kappa_init=4.0,
    kappa_max=100.0,
    batch=512,
    keep_w=False,
    verbose=False,
):
    """Fit a parametric grid posterior to projected reconstructions.

    z: (N, k) scores from basis.project. t_*/d_*: presented target / distractor
    values, used to place the IO-structured component means ("io") or to
    initialise them ("free"). kappa_max should stay below what the grid can
    resolve (roughly 1 / step^2; 5 deg step -> ~130).

    Returns a dict of fitted parameters (N, 4 each), the circular summary of
    each fitted posterior (color, R_color, ori, R_ori), in-subspace residual
    ||z - Z^T w||^2 and relative residual (residual / ||z||^2). Grid weights w
    (N, K) are returned on CPU only if keep_w=True (~1 GB for the full grid).
    """
    if family not in ("io", "free"):
        raise ValueError("family must be 'io' or 'free'")
    N = z.shape[0]
    keys = ["log_pi", "mu_c", "mu_o", "k_c", "k_o", "resid", "rel_resid",
            "color", "R_color", "ori", "R_ori"] + (["w"] if keep_w else [])
    out = {key: [] for key in keys}
    log_kmax = math.log(kappa_max)

    for s in range(0, N, batch):
        sl = slice(s, min(s + batch, N))
        zb = z[sl]
        n = zb.shape[0]
        dev = zb.device
        mu_c0, mu_o0 = io_component_means(t_c[sl], t_o[sl], d_c[sl], d_o[sl])
        log_pi = torch.zeros(n, 4, device=dev, requires_grad=True)

        if family == "io":
            # Tied concentrations: [colour shared, colour indep, ori shared, ori indep]
            log_k = torch.full((n, 4), math.log(kappa_init), device=dev, requires_grad=True)
            params = [log_pi, log_k]
        else:
            mu_c = mu_c0.clone().requires_grad_(True)
            mu_o = mu_o0.clone().requires_grad_(True)
            log_kc = torch.full((n, 4), math.log(kappa_init), device=dev, requires_grad=True)
            log_ko = torch.full((n, 4), math.log(kappa_init), device=dev, requires_grad=True)
            params = [log_pi, mu_c, mu_o, log_kc, log_ko]

        def current():
            if family == "io":
                lk = _soft_cap(log_k, log_kmax).exp()
                kc = torch.stack([lk[:, 0], lk[:, 0], lk[:, 1], lk[:, 1]], dim=1)
                ko = torch.stack([lk[:, 2], lk[:, 3], lk[:, 2], lk[:, 3]], dim=1)
                return log_pi, mu_c0, mu_o0, kc, ko
            return (
                log_pi,
                mu_c,
                mu_o,
                _soft_cap(log_kc, log_kmax).exp(),
                _soft_cap(log_ko, log_kmax).exp(),
            )

        scale = (zb**2).sum(1).clamp_min(1e-12)  # per-trial normalisation
        opt = torch.optim.Adam(params, lr=lr)
        for it in range(steps):
            opt.zero_grad()
            w = mixture_grid_weights(*current(), basis.grid_c, basis.grid_o)
            loss = (((zb - w @ basis.Z) ** 2).sum(1) / scale).sum()
            loss.backward()
            opt.step()
            if verbose and (it % 100 == 0 or it == steps - 1):
                print(f"[fit:{family}] trials {s}-{s + n}  step {it}  mean rel resid {loss.item() / n:.4g}")

        with torch.no_grad():
            lp, mc, mo, kc, ko = current()
            w = mixture_grid_weights(lp, mc, mo, kc, ko, basis.grid_c, basis.grid_o)
            res = ((zb - w @ basis.Z) ** 2).sum(1)
            vals = {
                "log_pi": torch.log_softmax(lp, 1),
                "mu_c": mc % TWO_PI,
                "mu_o": mo % TWO_PI,
                "k_c": kc,
                "k_o": ko,
                "resid": res,
                "rel_resid": res / scale,
                **circular_summary(w, basis),
            }
            if keep_w:
                vals["w"] = w.cpu()
            for key in keys:
                out[key].append(vals[key].detach())

    return {key: torch.cat(v) for key, v in out.items()}


def probs_to_pq(probs):
    """Convert the four causal-state priors into (p_1, p_2, q).

    Inverse of the prior construction in main_gabors.py:
    probs = [p1 p2 + q r, p1 (1-p2) - q r, (1-p1) p2 - q r, (1-p1)(1-p2) + q r],
    r = sqrt(p1 (1-p1) p2 (1-p2)). p_1: colour shared, p_2: orientation shared.
    """
    p1 = probs[0] + probs[1]
    p2 = probs[0] + probs[2]
    r = torch.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
    q = (probs[0] - p1 * p2) / r
    return p1, p2, q


def fit_pooled_io(
    basis,
    z,
    t_c,
    t_o,
    d_c,
    d_o,
    steps=2000,
    batch=1024,
    lr=0.03,
    kappa_init=4.0,
    kappa_max=100.0,
    seed=0,
    verbose=False,
):
    """Fit one ideal observer (state priors, kappa_1, kappa_2) to all trials.

    The four state priors are parameterised by a softmax (3 free parameters,
    one-to-one with p_1, p_2, q). Each step uses a random minibatch of trials;
    the loss is the mean per-trial relative residual, as in fit_posterior.

    Returns dict with probs (4,), p1, p2, q, k_1, k_2 and the per-trial
    in-subspace residual and relative residual for the fitted observer.
    """
    dev = z.device
    N = z.shape[0]
    logits = torch.zeros(4, device=dev, requires_grad=True)
    log_k = torch.full((2,), math.log(kappa_init), device=dev, requires_grad=True)
    opt = torch.optim.Adam([logits, log_k], lr=lr)
    g = torch.Generator(device=dev).manual_seed(seed)
    log_kmax = math.log(kappa_max)

    def predict(sl_idx):
        k = _soft_cap(log_k, log_kmax).exp()
        p = io_posterior_params(
            t_c[sl_idx], t_o[sl_idx], d_c[sl_idx], d_o[sl_idx], k[0], k[1],
            torch.softmax(logits, 0),
        )
        return mixture_grid_weights(**p, grid_c=basis.grid_c, grid_o=basis.grid_o) @ basis.Z

    for it in range(steps):
        idx = torch.randint(0, N, (min(batch, N),), device=dev, generator=g)
        zb = z[idx]
        opt.zero_grad()
        loss = (((zb - predict(idx)) ** 2).sum(1) / (zb**2).sum(1).clamp_min(1e-12)).mean()
        loss.backward()
        opt.step()
        if verbose and (it % 200 == 0 or it == steps - 1):
            print(f"[pooled-io] step {it}  mean rel resid {loss.item():.4g}")

    with torch.no_grad():
        res = []
        for s in range(0, N, batch):
            idx = torch.arange(s, min(s + batch, N), device=dev)
            res.append(((z[idx] - predict(idx)) ** 2).sum(1))
        res = torch.cat(res)
        probs = torch.softmax(logits, 0)
        p1, p2, q = probs_to_pq(probs)
        k = _soft_cap(log_k, log_kmax).exp()
    return {
        "probs": probs.detach(),
        "p1": p1.item(),
        "p2": p2.item(),
        "q": q.item(),
        "k_1": k[0].item(),
        "k_2": k[1].item(),
        "resid": res,
        "rel_resid": res / (z**2).sum(1).clamp_min(1e-12),
    }


# -----------------------------------------------------------------------------
# Summaries
# -----------------------------------------------------------------------------


@torch.no_grad()
def circular_summary(w, basis):
    """Circular mean and resultant length of each feature's marginal.

    Same quantities as the decision-head / IO readout in test_gabors.py:
    colour angle and R, orientation angle (doubled-angle space) and R.
    """
    vc = torch.stack([w @ torch.cos(basis.grid_c), w @ torch.sin(basis.grid_c)], 1)
    vo = torch.stack([w @ torch.cos(basis.grid_o), w @ torch.sin(basis.grid_o)], 1)
    return {
        "color": torch.atan2(vc[:, 1], vc[:, 0]),
        "R_color": vc.norm(dim=1),
        "ori": torch.atan2(vo[:, 1], vo[:, 0]),
        "R_ori": vo.norm(dim=1),
    }


# -----------------------------------------------------------------------------
# CLI: build and validate a basis once, then reuse it from test_gabors.py
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    from models import get_feature_extractor

    ap = argparse.ArgumentParser()
    ap.add_argument("--n-grid", type=int, default=72)
    ap.add_argument("--k", type=int, default=384)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--out", default="template_basis_gabors.pt")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = get_feature_extractor(device)
    basis = TemplateBasis.build(fe, n_grid=args.n_grid, k=args.k, chunk=args.chunk, device=device)
    print(validate_basis(basis, fe, device=device))
    basis.save(args.out)
    print(f"Saved basis to {args.out}")
