"""
Decode the posterior represented by the reconstruction head of a trained
myConvRNN (Gabor task) and compare it with the decision head and the ideal
observer.

Pipeline
  1. Build (or load) the PCA template basis (decode_recon.TemplateBasis) and
     check it on single stimuli and two-stimulus mixtures.
  2. Run the deterministic test grid from test_gabors.py (Delta colour x
     Delta orientation x target anchors), collecting the decision-head output
     and the reconstruction averaged over the response window. Reconstructions
     are projected onto the basis on the fly, so no feature maps are stored.
  3. Fit posteriors to each reconstruction:
        free         - 4-component von Mises mixture, free means
        IO-structured - IO component means, free state weights / concentrations
        pooled IO    - one ideal observer (state priors -> p1, p2, q; kappa_1,
                       kappa_2) shared by all trials
     and evaluate the true IO (the parameters given on the command line).
  4. Residual ladder: fraction of reconstruction energy left unexplained by
        span of templates  <=  free  <=  IO-structured  <=  pooled IO  <=  true IO
  5. Save per-trial results (.npz), a summary (.json) and four figures.

Usage
  python gabor_decode_posterior.py --checkpoint 2d_conv_rnn_both_gabors_q5_target2.pth

The basis depends only on the stimulus and the frozen feature extractor, so it
is built once (default: template_basis_gabors.pt) and reused across checkpoints.
"""

import argparse
import json
import math
import os

import numpy as np
import torch
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import decode_recon as dr
from lib import ideal_observer_2d, make_gabors, preprocess
from models import get_feature_extractor, myConvRNN

# Colours: categorical slots 1-3 of the dataviz default palette
C_NET = "#257de0"  # network (decoded posterior)
C_IO = "#f47230"  # ideal observer
C_DEC = "#00b894"  # decision head


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="myConvRNN state_dict (.pth)")
    ap.add_argument("--rnn-hidden-size", type=int, default=512)
    ap.add_argument("--basis", default="template_basis_gabors.pt", help="basis file; built if missing")
    ap.add_argument("--n-grid", type=int, default=72, help="quadrature grid points per feature")
    ap.add_argument("--k", type=int, default=384, help="PCA components")
    ap.add_argument("--n-power", type=int, default=2, help="power iterations for the randomised SVD")
    ap.add_argument("--basis-chunk", type=int, default=64, help="templates rendered per chunk")
    # Ideal observer used as benchmark (defaults: training values in main_gabors.py)
    ap.add_argument("--io-k1", type=float, default=5.0, help="IO colour concentration")
    ap.add_argument("--io-k2", type=float, default=5.0, help="IO orientation concentration (doubled-angle)")
    ap.add_argument("--p1", type=float, default=0.5)
    ap.add_argument("--p2", type=float, default=0.5)
    ap.add_argument("--q", type=float, default=0.5)
    # Test grid (as in test_gabors.py)
    ap.add_argument("--n-c", type=int, default=37)
    ap.add_argument("--n-o", type=int, default=37)
    ap.add_argument("--n-targets", type=int, default=36)
    ap.add_argument("--batch-size", type=int, default=64)
    # Fitting
    ap.add_argument("--fit-steps", type=int, default=600)
    ap.add_argument("--fit-batch", type=int, default=512)
    ap.add_argument("--pooled-steps", type=int, default=2000)
    ap.add_argument("--kappa-max", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-prefix", default="posterior_decoding")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def state_probs(p1, p2, q):
    r = (p1 * (1 - p1) * p2 * (1 - p2)) ** 0.5
    return torch.tensor(
        [p1 * p2 + q * r, p1 * (1 - p2) - q * r, (1 - p1) * p2 - q * r, (1 - p1) * (1 - p2) + q * r]
    )


def angle_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi


# -----------------------------------------------------------------------------
# Network evaluation on the deterministic test grid
# -----------------------------------------------------------------------------


@torch.no_grad()
def run_network(model, fe, basis, args, device):
    dt = 0.01
    prestim, stim1, stim2, delay, resp = (int(t / dt) for t in (0.1, 0.25, 0.25, 0.1, 0.1))

    delta_c = torch.linspace(-math.pi, math.pi, args.n_c)
    delta_o = torch.linspace(-math.pi, math.pi, args.n_o)
    anchors = torch.linspace(0, 2 * math.pi, args.n_targets + 1)[:-1]
    # Order (delta_c, delta_o, anchor) matches test_gabors.py
    dc_g, do_g, a_g = torch.meshgrid(delta_c, delta_o, anchors, indexing="ij")
    #
    # Decouple target colour and orientation
    g = torch.Generator().manual_seed(1)
    perms = torch.stack(
        [torch.randperm(args.n_targets, generator=g) for _ in range(args.n_c * args.n_o)]
    ).view(args.n_c, args.n_o, args.n_targets)

    tc = a_g.reshape(-1)
    to = anchors[perms].reshape(-1)
    dc = (tc + dc_g.reshape(-1)) % (2 * math.pi)
    do = (to + do_g.reshape(-1)) % (2 * math.pi)

    loader = DataLoader(TensorDataset(tc, dc, to, do), batch_size=args.batch_size, shuffle=False)
    dec_all, z_all, oe_all, e_all = [], [], [], []
    for btc, bdc, bto, bdo in tqdm(loader, desc="network"):
        btc, bdc, bto, bdo = (x.to(device) for x in (btc, bdc, bto, bdo))
        n = btc.shape[0]
        img_t = (make_gabors(224, 0.4, bto / 2, 0.25, 0.0, 1.0, device) + 1) / 2
        img_d = (make_gabors(224, 0.4, bdo / 2, 0.25, 0.0, 1.0, device) + 1) / 2
        f_t = fe(preprocess(img_t, btc, device))
        f_d = fe(preprocess(img_d, bdc, device))

        # Distractor first, target second (as in main_gabors.py / test_gabors.py)
        proj_1 = model.project_input(model.encode_stimulus(f_d))
        proj_2 = model.project_input(model.encode_stimulus(f_t))
        proj_b = model.project_input(torch.zeros_like(model.encode_stimulus(f_d)))

        h = model.init_hidden(n, device)
        for proj, steps in ((proj_b, prestim), (proj_1, stim1), (proj_2, stim2), (proj_b, delay)):
            for _ in range(steps):
                h = model.step(h, proj, 0.0, return_output=False)
        decs, recon_sum = [], None
        for _ in range(resp):
            h, (d, r) = model.step(h, proj_b, 0.0, return_output=True)
            decs.append(d)
            recon_sum = r if recon_sum is None else recon_sum + r
        z, oe, e = basis.project(recon_sum / resp)
        dec_all.append(torch.stack(decs, 1).mean(1))
        z_all.append(z)
        oe_all.append(oe)
        e_all.append(e)

    return {
        "tc": tc.to(device), "dc": dc.to(device), "to": to.to(device), "do": do.to(device),
        "decision": torch.cat(dec_all), "z": torch.cat(z_all),
        "out_energy": torch.cat(oe_all), "energy": torch.cat(e_all),
        "delta_c": delta_c, "delta_o": delta_o,
    }


# -----------------------------------------------------------------------------
# Figures
# -----------------------------------------------------------------------------


def grid_mean(x, args):
    return x.detach().cpu().float().view(args.n_c, args.n_o, args.n_targets).mean(2).numpy()


def heat(ax, vals, title, cmap, vmin=None, vmax=None, norm=None, cbar_label="", cbar=True):
    im = ax.imshow(
        vals.T, origin="lower", extent=[-180, 180, -90, 90], aspect="auto",
        cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax, norm=norm,
    )
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(r"$\Delta$ colour (distractor − target) [deg]")
    ax.set_ylabel(r"$\Delta$ orientation [visual deg]")
    if cbar:
        ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    return im


def make_figures(res, args):
    prefix = args.out_prefix
    sources = [("Decision head", "dec"), ("Decoded posterior (free fit)", "free"), ("Ideal observer", "io")]

    # 1. Biases ---------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for row, (feat, unit) in enumerate([("ori", "visual deg"), ("color", "deg")]):
        maps = [grid_mean(res[f"bias_{feat}_{s}"], args) for _, s in sources]
        lim = max(np.abs(m).max() for m in maps)
        name = "Orientation" if feat == "ori" else "Colour"
        for ax, (label, _), m in zip(axes[row], sources, maps):
            heat(ax, m, f"{label}: {name.lower()} bias", "coolwarm", -lim, lim, cbar_label=f"bias [{unit}]")
    fig.suptitle("Response bias (response − target), averaged over target anchors")
    fig.savefig(f"{prefix}_bias.png", dpi=200)
    plt.close(fig)

    # 2. Resultant lengths ----------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    for row, feat in enumerate(["ori", "color"]):
        maps = [grid_mean(res[f"R_{feat}_{s}"], args) for _, s in sources]
        hi = max(m.max() for m in maps)
        name = "Orientation" if feat == "ori" else "Colour"
        for ax, (label, _), m in zip(axes[row], sources, maps):
            heat(ax, m, f"{label}: {name.lower()} R", "Blues", 0, hi, cbar_label="resultant length R")
    fig.suptitle("Resultant length R (posterior concentration), averaged over target anchors")
    fig.savefig(f"{prefix}_R.png", dpi=200)
    plt.close(fig)

    # 3. Residual ladder ------------------------------------------------------
    steps = [
        ("Outside template span", "ladder_span"),
        ("Free mixture", "ladder_free"),
        ("IO-structured", "ladder_iostruct"),
        ("Pooled IO (fitted p, q, κ)", "ladder_pooled"),
        ("True IO (given p, q, κ)", "ladder_trueio"),
    ]
    maps = [np.clip(grid_mean(res[key], args), 1e-6, None) for _, key in steps]
    norm = LogNorm(vmin=min(m.min() for m in maps), vmax=max(m.max() for m in maps))
    fig, axes = plt.subplots(1, 5, figsize=(26, 5), constrained_layout=True)
    for ax, (label, key), m in zip(axes, steps, maps):
        med = res[key].median().item()
        im = heat(ax, m, f"{label}\nmedian {100 * med:.2f}% of energy", "Purples", norm=norm, cbar=False)
    fig.colorbar(im, ax=list(axes), fraction=0.015, pad=0.01, label="unexplained fraction of energy (log scale)")
    fig.suptitle("Residual ladder: fraction of reconstruction energy each model leaves unexplained "
                 "(each step adds a constraint)")
    fig.savefig(f"{prefix}_residual_ladder.png", dpi=200)
    plt.close(fig)

    # 4. IO structure diagnostics ---------------------------------------------
    dc_deg = np.degrees(res["delta_c"].numpy())
    do_deg = np.degrees(res["delta_o"].numpy()) / 2
    pooled = res["pooled"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

    def curve(x, axis):  # average grid map over the other delta
        return lambda key: grid_mean(res[key], args).mean(axis)

    for col, (feat, x, other_axis, xl) in enumerate([
        ("c", dc_deg, 1, r"$\Delta$ colour [deg]"),
        ("o", do_deg, 0, r"$\Delta$ orientation [visual deg]"),
    ]):
        f = curve(x, other_axis)
        name = "colour" if feat == "c" else "orientation"
        ax = axes[0, col]
        ax.plot(x, f(f"p_shared_{feat}_net"), color=C_NET, lw=2, label="Network (IO-structured fit)")
        ax.plot(x, f(f"p_shared_{feat}_io"), color=C_IO, lw=2, ls="--", label="True IO")
        ax.plot(x, f(f"p_shared_{feat}_pooled"), color=C_IO, lw=1.5, ls=":", label="Pooled IO fit")
        ax.set_ylim(0, 1)
        ax.set_xlabel(xl)
        ax.set_ylabel(f"P({name} shared | stimuli)")
        ax.set_title(f"Posterior probability that {name} is shared")
        ax.legend(loc="best", framealpha=0.85)
        ax.grid(alpha=0.3)

        ax = axes[1, col]
        ax.plot(x, f(f"kshared_{feat}_net"), color=C_NET, lw=2, label="Network, shared component")
        ax.plot(x, f(f"kindep_{feat}_net"), color=C_NET, lw=2, ls=":", label="Network, independent component")
        ax.plot(x, f(f"kshared_{feat}_io"), color=C_IO, lw=2, ls="--", label=r"True IO, shared ($\kappa_{eff}$)")
        ax.plot(x, f(f"kindep_{feat}_io"), color=C_IO, lw=1.5, ls="-.", label=r"True IO, independent ($\kappa$)")
        ax.set_xlabel(xl)
        ax.set_ylabel(f"{name} concentration κ" + (" (doubled-angle)" if feat == "o" else ""))
        ax.set_title(f"Fitted {name} concentrations (IO-structured fit)")
        ax.legend(loc="best", framealpha=0.85)
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"IO structure. Pooled IO fit: p1 = {pooled['p1']:.3f}, p2 = {pooled['p2']:.3f}, "
        f"q = {pooled['q']:.3f}, κ1 = {pooled['k_1']:.2f}, κ2 = {pooled['k_2']:.2f}   "
        f"(true IO: p1 = {args.p1}, p2 = {args.p2}, q = {args.q}, κ1 = {args.io_k1}, κ2 = {args.io_k2})"
    )
    fig.savefig(f"{prefix}_io_structure.png", dpi=200)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main():
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)

    fe = get_feature_extractor(device)
    fe.eval()

    # Basis -------------------------------------------------------------------
    if os.path.exists(args.basis):
        basis = dr.TemplateBasis.load(args.basis, device)
        print(f"Loaded basis '{args.basis}' (K={basis.grid_c.numel()}, k={basis.V.shape[0]}, "
              f"{100 * basis.explained:.3f}% variance)")
    else:
        basis = dr.TemplateBasis.build(
            fe, n_grid=args.n_grid, k=args.k, n_power=args.n_power, chunk=args.basis_chunk, device=device
        )
        basis.save(args.basis)
        print(f"Saved basis to '{args.basis}'")
    validation = dr.validate_basis(basis, fe, device=device)
    print("Basis validation (relative out-of-subspace energy):", validation)

    # Model -------------------------------------------------------------------
    model = myConvRNN(task="both", rnn_hidden_size=args.rnn_hidden_size, output_size=4)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device).eval()

    net = run_network(model, fe, basis, args, device)
    tc, dc, to, do, z = net["tc"], net["dc"], net["to"], net["do"], net["z"]
    probs = state_probs(args.p1, args.p2, args.q).to(device)

    # Ideal observer ----------------------------------------------------------
    io_an = ideal_observer_2d(tc, to, dc, do, args.io_k1, args.io_k2, probs, device)
    z_io, _, _ = dr.io_optimal_reconstruction(basis, tc, to, dc, do, args.io_k1, args.io_k2, probs)
    io_par = dr.io_posterior_params(tc, to, dc, do, args.io_k1, args.io_k2, probs)

    # Fits --------------------------------------------------------------------
    fits = {}
    for fam in ("free", "io"):
        print(f"Fitting '{fam}' family ...")
        fits[fam] = dr.fit_posterior(
            basis, z, tc, to, dc, do, family=fam, steps=args.fit_steps,
            batch=args.fit_batch, kappa_max=args.kappa_max,
        )
    print("Fitting pooled IO ...")
    pooled = dr.fit_pooled_io(
        basis, z, tc, to, dc, do, steps=args.pooled_steps, kappa_max=args.kappa_max,
        seed=args.seed, verbose=True,
    )
    pooled_par = dr.io_posterior_params(tc, to, dc, do, pooled["k_1"], pooled["k_2"], pooled["probs"])

    # Collect results ---------------------------------------------------------
    dec = net["decision"]
    readouts = {
        "dec": (torch.atan2(dec[:, 1], dec[:, 0]), dec[:, :2].norm(dim=1),
                torch.atan2(dec[:, 3], dec[:, 2]), dec[:, 2:].norm(dim=1)),
        "free": (fits["free"]["color"], fits["free"]["R_color"], fits["free"]["ori"], fits["free"]["R_ori"]),
        "iostruct": (fits["io"]["color"], fits["io"]["R_color"], fits["io"]["ori"], fits["io"]["R_ori"]),
        "io": (torch.atan2(io_an[:, 1], io_an[:, 0]), io_an[:, :2].norm(dim=1),
               torch.atan2(io_an[:, 3], io_an[:, 2]), io_an[:, 2:].norm(dim=1)),
    }
    res = {"delta_c": net["delta_c"], "delta_o": net["delta_o"], "pooled": pooled}
    for s, (col, rc, ori, ro) in readouts.items():
        res[f"color_{s}"] = col
        res[f"ori_{s}"] = ori
        res[f"bias_color_{s}"] = torch.rad2deg(angle_diff(col, tc))
        res[f"bias_ori_{s}"] = torch.rad2deg(angle_diff(ori, to)) / 2  # visual degrees
        res[f"R_color_{s}"] = rc
        res[f"R_ori_{s}"] = ro

    oe, e = net["out_energy"], net["energy"]
    res["ladder_span"] = oe / e
    res["ladder_free"] = (oe + fits["free"]["resid"]) / e
    res["ladder_iostruct"] = (oe + fits["io"]["resid"]) / e
    res["ladder_pooled"] = (oe + pooled["resid"]) / e
    res["ladder_trueio"] = (oe + ((z - z_io) ** 2).sum(1)) / e

    # State posteriors (P(feature shared)) and concentrations
    def p_shared(log_pi):
        p = torch.softmax(log_pi, 1)
        return p[:, 0] + p[:, 1], p[:, 0] + p[:, 2]

    for tag, lp in (("net", fits["io"]["log_pi"]), ("io", io_par["log_pi"]), ("pooled", pooled_par["log_pi"])):
        res[f"p_shared_c_{tag}"], res[f"p_shared_o_{tag}"] = p_shared(lp)
    for tag, par in (("net", fits["io"]), ("io", io_par)):
        # state order: 0 (c sh, o sh), 1 (c sh, o ind), 2 (c ind, o sh), 3 (c ind, o ind)
        res[f"kshared_c_{tag}"], res[f"kindep_c_{tag}"] = par["k_c"][:, 0], par["k_c"][:, 2]
        res[f"kshared_o_{tag}"], res[f"kindep_o_{tag}"] = par["k_o"][:, 0], par["k_o"][:, 1]

    # Ladder sanity: with exact optimisation each step can only add residual
    order = ["ladder_span", "ladder_free", "ladder_iostruct", "ladder_pooled", "ladder_trueio"]
    violations = {
        f"{a}>{b}": int((res[a] > res[b] + 1e-4).sum().item()) for a, b in zip(order[:-1], order[1:])
    }

    # Save --------------------------------------------------------------------
    arrays = {"target_color": tc, "distractor_color": dc, "target_ori": to, "distractor_ori": do,
              "decision": dec, "z": z, "out_energy": oe, "energy": e}
    for key, v in res.items():
        if torch.is_tensor(v) and v.shape[:1] == tc.shape[:1]:
            arrays[key] = v
    for fam, fit in fits.items():
        for key in ("log_pi", "mu_c", "mu_o", "k_c", "k_o", "rel_resid"):
            arrays[f"fit_{fam}_{key}"] = fit[key]
    np.savez_compressed(f"{args.out_prefix}_results.npz",
                        **{k: v.detach().cpu().numpy() for k, v in arrays.items()})

    summary = {
        "checkpoint": args.checkpoint,
        "basis": {"file": args.basis, "K": basis.grid_c.numel(), "k": basis.V.shape[0],
                  "explained_variance": basis.explained, "validation": validation},
        "true_io": {"p1": args.p1, "p2": args.p2, "q": args.q, "k_1": args.io_k1, "k_2": args.io_k2},
        "pooled_io_fit": {k: pooled[k] for k in ("p1", "p2", "q", "k_1", "k_2")},
        "ladder_median_unexplained_fraction": {k: res[k].median().item() for k in order},
        "ladder_violations": violations,
        "note": "Orientation biases in visual degrees; orientation kappas in doubled-angle space.",
    }
    with open(f"{args.out_prefix}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    make_figures(res, args)
    print(f"Saved {args.out_prefix}_results.npz, {args.out_prefix}_summary.json and 4 figures "
          f"({args.out_prefix}_bias/_R/_residual_ladder/_io_structure.png)")


if __name__ == "__main__":
    main()
