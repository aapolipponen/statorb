#!/usr/bin/env python3
"""An Apophis-like Earth encounter on 2029 April 13, propagated with IAS15.

The script builds a synthetic near-Earth asteroid that passes 38,000 km from
the geocentre at 2029-04-13 21:46 UTC with a 7.4 km/s perigee speed (close to
(99942) Apophis), then

1. propagates it back 200 days and forward through the encounter with the
   IAS15 N-body integrator and its 6x6 variational state transition matrix,
2. reports the perigee distance, the change of the heliocentric orbit
   (Aten before, Apollo after) and the Earth MOID before and after,
3. computes topocentric ephemerides from Rubin Observatory (X05) with the
   1-sigma sky-plane covariance ellipse around the encounter.

It uses the built-in analytical planetary ephemeris; set ``STATORB_BSP`` to a JPL
``de440s.bsp`` for DE440 forces. The orbit is illustrative, not the JPL solution.
"""

from __future__ import annotations

import os

import numpy as np

import statorb

AU_KM = 1.495978707e8
KMS_TO_AUD = 86400.0 / AU_KM
RAD_TO_ARCSEC = 206264.80624709636


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def main() -> None:
    bsp = os.environ.get("STATORB_BSP", "")
    ctx = (
        statorb.EphemerisContext.from_spk(bsp)
        if bsp and os.path.isfile(bsp)
        else statorb.EphemerisContext.analytical()
    )
    print(f"statorb {statorb.__version__}  |  ephemeris: {'SPK ' + bsp if ctx.is_spk else 'analytical'}")

    # ---------------------------------------------- synthetic encounter geometry
    t_ca = statorb.convert_epoch(statorb.iso_to_mjd("2029-04-13T21:46:00Z", scale="UTC"), "UTC", "TT")
    earth = ctx.body_state("Earth", t_ca, timescale="TT", frame="ecliptic")
    r_hat = unit(earth[:3])
    h_hat = unit(np.cross(earth[:3], earth[3:]))
    t_hat = np.cross(h_hat, r_hat)
    # Aten-like heliocentric velocity at 1 AU (a ~ 0.92 AU, e ~ 0.19, i ~ 3.3 deg):
    # slower along-track than Earth, with radial and out-of-plane components.
    v_ast = (28.06 * t_hat + 4.85 * r_hat + 1.60 * h_hat) * KMS_TO_AUD
    v_rel_dir = unit(v_ast - earth[3:])
    offset_dir = unit(np.cross(v_rel_dir, h_hat))  # perpendicular to v_rel: perigee point
    state_ca = np.concatenate(
        [earth[:3] + 38_000.0 / AU_KM * offset_dir, earth[3:] + 7.42 * KMS_TO_AUD * v_rel_dir]
    )

    # -------------------------------- 1. IAS15 back 200 d, then forward with STM
    t0 = t_ca - 200.0
    state0, _ = statorb.propagate_batch(
        state_ca.reshape(1, 6), t_ca, t0, dyn_model="N", integrator="ias15", relativity=True, ctx=ctx
    )
    kep0 = statorb.transform_elements(state0, "cartesian", "keplerian", t0)[0]
    print(f"\nOrbit at {statorb.mjd_to_iso(t0)} TT: a = {kep0[0]:.5f} AU, e = {kep0[1]:.5f}, "
          f"i = {np.rad2deg(kep0[2]):.3f} deg -> {statorb.classify_orbit(kep0)}")

    # Dense geocentric distance scan +-1 d around the encounter (1-minute steps).
    grid = t_ca + np.arange(-1.0, 1.0, 1.0 / 1440.0)
    scan = statorb.ephemeris_batch(state0, t0, 19.1, 0.24, grid, "500", dyn_model="N", ctx=ctx)
    k = int(np.argmin(scan["delta_au"][0]))
    print(f"Perigee: {statorb.mjd_to_iso(grid[k])} TT at {scan['delta_au'][0, k] * AU_KM:,.0f} km "
          f"from the geocentre (V = {scan['v_mag'][0, k]:.1f})")

    t1 = t_ca + 200.0
    state1, stm = statorb.propagate_batch(
        state0, t0, t1, dyn_model="N", integrator="ias15", with_stm=True, ctx=ctx
    )
    kep1 = statorb.transform_elements(state1, "cartesian", "keplerian", t1)[0]
    print(f"Orbit at {statorb.mjd_to_iso(t1)} TT: a = {kep1[0]:.5f} AU, e = {kep1[1]:.5f}, "
          f"i = {np.rad2deg(kep1[2]):.3f} deg -> {statorb.classify_orbit(kep1)}")
    print(f"Encounter changed a by {kep1[0] - kep0[0]:+.5f} AU; "
          f"STM growth max|Phi| = {np.max(np.abs(stm[0])):.3e}, det(Phi) = {np.linalg.det(stm[0]):.6f}")

    # ------------------------------------------------------------- 2. Earth MOID
    for label, t, kep in (("pre-encounter", t0, kep0), ("post-encounter", t1, kep1)):
        e_state = ctx.body_state("Earth", t, timescale="TT", frame="ecliptic")
        e_kep = statorb.transform_elements(e_state.reshape(1, 6), "cartesian", "keplerian", t)[0]
        d = statorb.moid(e_kep, kep)
        print(f"Earth MOID ({label}): {d:.6f} AU = {d * AU_KM:,.0f} km")

    # ------------------- 3. Rubin (X05) ephemerides with sky-plane covariance
    # 1-sigma Cartesian uncertainty at t0: 30 km in position, 1 cm/s in velocity.
    sig_r = 30.0 / AU_KM
    sig_v = 1e-5 * KMS_TO_AUD
    cov0 = np.diag([sig_r**2] * 3 + [sig_v**2] * 3).reshape(1, 6, 6)
    cov_ca = stm[0] @ cov0[0] @ stm[0].T  # linear covariance transport through the flyby
    print(f"\nPosition 1-sigma: {sig_r * AU_KM:.0f} km at t0 -> "
          f"{np.sqrt(np.max(np.linalg.eigvalsh(cov_ca[:3, :3]))) * AU_KM:,.0f} km at t0+400 d")

    epochs = t_ca + np.array([-3.0, -2.0, -1.0, -0.25, 0.25, 1.0, 2.0])
    eph = statorb.ephemeris_covariance_batch(
        state0, cov0, t0, 19.1, 0.24, epochs, "X05", dyn_model="N", ctx=ctx
    )
    print("\nTopocentric ephemeris from Rubin Observatory (X05), 1-sigma ellipse:")
    print(f"{'UTC':<20} {'RA deg':>11} {'Dec deg':>10} {'Delta km':>12} {'V':>5} "
          f"{'smaj as':>8} {'smin as':>8} {'PA deg':>7}")
    for j, t in enumerate(epochs):
        utc = statorb.mjd_to_iso(statorb.convert_epoch(t, "TT", "UTC"), scale="UTC")[:19]
        print(f"{utc:<20} {np.rad2deg(eph['ra_rad'][0, j]):11.5f} {np.rad2deg(eph['dec_rad'][0, j]):+10.5f} "
              f"{eph['delta_au'][0, j] * AU_KM:12,.0f} {eph['v_mag'][0, j]:5.1f} "
              f"{eph['semi_major_rad'][0, j] * RAD_TO_ARCSEC:8.2f} "
              f"{eph['semi_minor_rad'][0, j] * RAD_TO_ARCSEC:8.2f} "
              f"{np.rad2deg(eph['pos_angle_rad'][0, j]):7.1f}")


if __name__ == "__main__":
    main()
