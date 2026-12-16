#!/usr/bin/env python3
"""Correlated Gaia DR4-style astrometry -> 2x2-weighted differential correction.

1. Simulates a main-belt asteroid observed 24 times over ~2 years by a
   spacecraft at Sun-Earth L2 (heliocentric position written to the
   ``x_gaia, y_gaia, z_gaia`` columns, as in Gaia FPR/DR4 SSO tables).
2. Writes a Gaia-format CSV with random and systematic per-transit errors and
   RA/Dec correlations, and adds noise drawn from the combined 2x2 covariance.
3. Parses it with ``statorb.parse_gaia_csv`` (which combines both 2x2 blocks).
4. Fits the orbit with ``statorb.differential_correction`` (IAS15 N-body) twice:
   with the full 2x2 weights and with the correlations dropped, and prints the
   post-fit residuals in mas, the formal covariance and the true error in sigma.

The synthetic truth uses the same geometric, light-time-corrected model as
the fitter, so the residuals reflect only the injected noise.
"""

from __future__ import annotations

import numpy as np

import statorb

AU_KM = 1.495978707e8
C_AU_DAY = 299792.458 * 86400.0 / AU_KM
RAD_TO_MAS = 206264.80624709636e3


def observed_radec(state0: np.ndarray, t0: float, t_obs: float, obs_pos: np.ndarray,
                   ctx: statorb.EphemerisContext) -> tuple[float, float]:
    """Light-time-iterated astrometric (RA, Dec) of `state0` (equatorial) seen from `obs_pos`."""
    lt = 0.0
    for _ in range(4):
        st, _ = statorb.propagate_batch(state0.reshape(1, 6), t0, t_obs - lt, dyn_model="N",
                                      integrator="ias15", frame="equatorial", ctx=ctx)
        rho = st[0, :3] - obs_pos
        lt = np.linalg.norm(rho) / C_AU_DAY
    return float(np.arctan2(rho[1], rho[0]) % (2 * np.pi)), float(np.arcsin(rho[2] / np.linalg.norm(rho)))


def build_csv(state0: np.ndarray, t0: float, ctx: statorb.EphemerisContext,
              rng: np.random.Generator) -> str:
    header = ("number_mp,denomination,epoch_utc,ra,dec,ra_error_random,dec_error_random,"
              "ra_dec_corr_random,ra_error_systematic,dec_error_systematic,"
              "ra_dec_corr_systematic,g_mag,x_gaia,y_gaia,z_gaia")
    rows = [header]
    # Gaia scans an object in bursts of transits separated by weeks to months.
    epochs_utc = np.sort(np.concatenate(
        [c + rng.uniform(0.0, 3.0, size=4) for c in t0 + np.array([0, 63, 190, 371, 555, 690])]
    ))
    for mjd_utc in epochs_utc:
        t_tt = statorb.convert_epoch(float(mjd_utc), "UTC", "TT")
        earth = ctx.observer_state("500", float(mjd_utc), timescale="UTC", frame="equatorial")
        gaia = earth[:3] * (1.0 + 0.01 / np.linalg.norm(earth[:3]))  # ~1.5e6 km anti-sunward
        ra, dec = observed_radec(state0, t0, t_tt, gaia, ctx)

        # Per-transit errors in mas (RA errors are for RA*cos(Dec), as in Gaia).
        sr, sd, cr = rng.uniform(0.6, 2.0), rng.uniform(0.6, 2.0), rng.uniform(-0.8, 0.8)
        ss_r, ss_d, cs = 0.4, 0.3, rng.uniform(-0.5, 0.5)
        cov = np.array([[sr**2 + ss_r**2, cr * sr * sd + cs * ss_r * ss_d],
                        [cr * sr * sd + cs * ss_r * ss_d, sd**2 + ss_d**2]])
        n_ra, n_dec = rng.multivariate_normal(np.zeros(2), cov) / RAD_TO_MAS
        ra_obs = np.rad2deg((ra + n_ra / np.cos(dec)) % (2 * np.pi))
        dec_obs = np.rad2deg(dec + n_dec)
        rows.append(
            f"433,SYNTH,{mjd_utc:.10f},{ra_obs:.12f},{dec_obs:.12f},{sr:.4f},{sd:.4f},{cr:.4f},"
            f"{ss_r:.4f},{ss_d:.4f},{cs:.4f},17.2,{gaia[0]:.12f},{gaia[1]:.12f},{gaia[2]:.12f}"
        )
    return "\n".join(rows) + "\n"


def report(label: str, fit: dict, truth: np.ndarray) -> None:
    res_ra = fit["residuals_ra_arcsec"] * 1e3
    res_dec = fit["residuals_dec_arcsec"] * 1e3
    diff = fit["state"] - truth
    mahal = float(np.sqrt(diff @ np.linalg.solve(fit["covariance"], diff)))
    sig = np.sqrt(np.diag(fit["covariance"]))
    print(f"\n{label}")
    print(f"  converged={fit['converged']} ({fit['iterations']} it), chi2 = {fit['chi2']:.2f}, "
          f"reduced chi2 = {fit['reduced_chi2']:.3f}, rms = {fit['rms_arcsec'] * 1e3:.3f} mas")
    print(f"  residual RA*cos(Dec): mean {res_ra.mean():+.3f}, std {res_ra.std():.3f} mas; "
          f"Dec: mean {res_dec.mean():+.3f}, std {res_dec.std():.3f} mas")
    print(f"  1-sigma position (x, y, z) = ({sig[0] * AU_KM:.3f}, {sig[1] * AU_KM:.3f}, "
          f"{sig[2] * AU_KM:.3f}) km;  velocity = ({sig[3] * AU_KM / 86.4:.3e}, "
          f"{sig[4] * AU_KM / 86.4:.3e}, {sig[5] * AU_KM / 86.4:.3e}) m/s")
    print(f"  true-state error |dr| = {np.linalg.norm(diff[:3]) * AU_KM:.3f} km, "
          f"Mahalanobis distance = {mahal:.2f} sigma (6 dof)")


def main() -> None:
    ctx = statorb.EphemerisContext.analytical()
    rng = np.random.default_rng(2026)
    t0 = 61000.0  # MJD TT, orbit epoch and start of the simulated campaign
    kep = np.array([[2.45, 0.16, np.deg2rad(9.2), np.deg2rad(141.0), np.deg2rad(37.0), np.deg2rad(12.0)]])
    truth = statorb.transform_elements(kep, "keplerian", "cartesian", t0, frame="equatorial")[0]

    csv_text = build_csv(truth, t0, ctx, rng)
    obs = statorb.parse_gaia_csv(csv_text)[0]
    n = len(obs["epoch_mjd_tt"])
    span = obs["epoch_mjd_tt"].max() - obs["epoch_mjd_tt"].min()
    print(f"statorb {statorb.__version__}: parsed {n} Gaia transits of '{obs['designation']}' over {span:.0f} d")
    print(f"  combined sigma(RA*cosDec) {obs['sigma_ra_rad'].min() * RAD_TO_MAS:.2f}-"
          f"{obs['sigma_ra_rad'].max() * RAD_TO_MAS:.2f} mas, "
          f"corr {obs['corr_ra_dec'].min():+.2f}..{obs['corr_ra_dec'].max():+.2f}")

    guess = truth + np.array([2e-5, -2e-5, 1e-5, 1e-7, -1e-7, 5e-8])
    common = dict(dyn_model="N", integrator="ias15", frame="equatorial",
                  outlier_rejection=False, max_iterations=30, ctx=ctx)
    fit_corr = statorb.differential_correction(guess, t0, obs, **common)
    report("Correlated 2x2 weights (full Gaia covariance)", fit_corr, truth)

    obs_uncorr = dict(obs, corr_ra_dec=np.zeros(n))
    fit_diag = statorb.differential_correction(guess, t0, obs_uncorr, **common)
    report("Correlations dropped (diagonal weights)", fit_diag, truth)

    print("\nFormal 6x6 covariance, correlated fit (AU, AU/day):")
    with np.printoptions(precision=3, suppress=False, linewidth=120):
        print(fit_corr["covariance"])


if __name__ == "__main__":
    main()
