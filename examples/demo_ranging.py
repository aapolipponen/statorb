#!/usr/bin/env python3
"""Short-arc orbit determination of the retrograde TNO 2008 KV42 with statorb.

Pipeline (the classic OpenOrb sequence, now parallel and in-process):

1. ``statistical_ranging`` on the 3-observation discovery tracklet
   (``K08K42V_ranging.mpc``): a non-Gaussian posterior orbit ensemble.
2. ``statistical_ranging`` + ``differential_correction`` (IAS15 N-body,
   Levenberg-Marquardt, sigma-clipping) on the 15-observation, 38-day arc
   (``K08K42V_lsl.mpc``).
3. ``volume_of_variation`` around the least-squares solution.
4. ``ephemeris_linking`` of the discovery-tracklet ensemble against the
   follow-up arc.

Usage::

    python examples/demo_ranging.py [DATA_DIR]

``DATA_DIR`` (or ``$STATORB_TEST_DATA``) must contain the two ``.mpc`` files;
by default the script uses the bundled ``tests/fixtures/`` directory.
Observatories 568, 807, and 696 are built into ``statorb``, or you may supply
a full MPC ``OBSCODE.dat`` via ``$STATORB_OBSCODE``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

import statorb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _find(env: str, candidates: list[Path]) -> Path | None:
    if os.environ.get(env):
        return Path(os.environ[env])
    for c in candidates:
        if c.exists():
            return c
    return None


def _summary(label: str, values: np.ndarray, weights: np.ndarray, unit: str) -> str:
    order = np.argsort(values)
    cdf = np.cumsum(weights[order]) / np.sum(weights)
    q = [values[order][np.searchsorted(cdf, p)] for p in (0.025, 0.5, 0.975)]
    return f"  {label:<6} median {q[1]:10.4f} {unit:<4} 95% CI [{q[0]:.4f}, {q[2]:.4f}]"


def main() -> int:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else _find(
        "STATORB_TEST_DATA", [ROOT / "tests" / "fixtures", HERE / "data"]
    )
    if data_dir is None or not (data_dir / "K08K42V_ranging.mpc").is_file():
        print("K08K42V_ranging.mpc not found: pass DATA_DIR or set STATORB_TEST_DATA", file=sys.stderr)
        return 2
    obscode = _find("STATORB_OBSCODE", [ROOT / "data" / "OBSCODE.dat"])
    ctx = statorb.EphemerisContext.analytical(obscode_path=str(obscode) if obscode else None)
    print(f"statorb {statorb.__version__}  |  ephemeris: {'SPK' if ctx.is_spk else 'analytical'}"
          f"  |  {ctx.observatory_count} observatories")

    # ------------------------------------------------------------------ 1. ranging
    tracklet = statorb.apply_veres2017_weights(
        statorb.parse_mpc80_file(str(data_dir / "K08K42V_ranging.mpc"))[0]
    )
    n_obs = len(tracklet["epoch_mjd_tt"])
    arc = tracklet["epoch_mjd_tt"].max() - tracklet["epoch_mjd_tt"].min()
    print(f"\n[1] Statistical ranging: {tracklet['designation']}, {n_obs} obs over {arc * 24:.2f} h")
    ens = statorb.statistical_ranging(
        tracklet,
        method="automatic",
        n_samples=500,
        max_trials=100_000,
        n_iterations=3,
        rho1_min=5.0,
        rho1_max=80.0,
        dchi2_max=30.0,
        dyn_model="2",
        seed=42,
        ctx=ctx,
    )
    w = ens["weights"]
    kep = ens["keplerian"]
    print(f"  accepted {ens['states'].shape[0]} orbits from {ens['n_trials']} trials "
          f"(acceptance {ens['acceptance_rate']:.2%}), best chi2 = {ens['best_chi2']:.3f}")
    print(_summary("a", kep[:, 0], w, "AU"))
    print(_summary("e", kep[:, 1], w, ""))
    print(_summary("i", np.rad2deg(kep[:, 2]), w, "deg"))
    print(_summary("rho1", ens["rho1_au"], w, "AU"))

    # ----------------------------------------------- 2. least squares (IAS15 N-body)
    arc_obs = statorb.apply_veres2017_weights(
        statorb.parse_mpc80_file(str(data_dir / "K08K42V_lsl.mpc"))[0]
    )
    span = arc_obs["epoch_mjd_tt"].max() - arc_obs["epoch_mjd_tt"].min()
    print(f"\n[2] Differential correction: {len(arc_obs['epoch_mjd_tt'])} obs over {span:.1f} d")
    missing = sorted({c for c in arc_obs["obs_code"] if not ctx.has_observatory(c)})
    if missing:
        print(f"  observatories {missing} unknown: set STATORB_OBSCODE to an MPC OBSCODE.dat", file=sys.stderr)
        return 2
    init = statorb.statistical_ranging(
        arc_obs, method="automatic", n_samples=200, max_trials=60_000, n_iterations=3,
        rho1_min=10.0, rho1_max=60.0, dchi2_max=50.0, dyn_model="2", seed=99, ctx=ctx,
    )
    best = int(np.argmin(init["chi2"]))
    fit = statorb.differential_correction(
        init["states"][best],
        init["epoch_mjd_tt"],
        arc_obs,
        dyn_model="N",
        integrator="ias15",
        frame="ecliptic",  # ensemble states are J2000 ecliptic
        outlier_rejection=True,
        outlier_sigma=4.0,
        max_iterations=50,
        ctx=ctx,
    )
    kep_fit = statorb.transform_elements(
        fit["state"].reshape(1, 6), "cartesian", "keplerian", fit["epoch_mjd_tt"]
    )[0]
    sig_pos_km = np.sqrt(np.diag(fit["covariance"])[:3]) * 1.495978707e8
    print(f"  converged={fit['converged']} after {fit['iterations']} iterations, "
          f"rms = {fit['rms_arcsec']:.3f}\", reduced chi2 = {fit['reduced_chi2']:.3f}, "
          f"{int(np.sum(fit['active_mask']))}/{len(fit['active_mask'])} obs kept")
    print(f"  a = {kep_fit[0]:.4f} AU  e = {kep_fit[1]:.4f}  i = {np.rad2deg(kep_fit[2]):.3f} deg "
          f"({statorb.classify_orbit(kep_fit)})")
    print(f"  1-sigma position (x, y, z) = ({sig_pos_km[0]:.3g}, {sig_pos_km[1]:.3g}, {sig_pos_km[2]:.3g}) km")

    # --------------------------------------------------------- 3. volume of variation
    vov = statorb.volume_of_variation(
        fit["state"], fit["covariance"], fit["epoch_mjd_tt"], arc_obs,
        n_points=41, dchi2_max=9.0, auto_scale=True, dyn_model="2", ctx=ctx, frame="ecliptic",
    )
    a_vov = vov["keplerian"][:, 0]
    print(f"\n[3] Volume of variation: {vov['states'].shape[0]} orbits, chi2_nominal = "
          f"{vov['chi2_nominal']:.3f}, a in [{np.nanmin(a_vov):.4f}, {np.nanmax(a_vov):.4f}] AU")

    # ------------------------------------------------------------ 4. ephemeris linking
    link = statorb.ephemeris_linking(ens, arc_obs, dyn_model="2", ctx=ctx)
    print("\n[4] Ephemeris linking (discovery-tracklet ensemble vs. 38-day arc)")
    print(f"  match score {link['match_score']:.3f}, overlap {link['overlap_fraction']:.2%}, "
          f"mean Mahalanobis {link['mean_mahalanobis']:.2f}, "
          f"best separation {link['best_angular_sep_arcsec']:.2f}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
