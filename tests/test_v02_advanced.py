"""End-to-end tests for statorb v0.2 advanced PyO3 bindings and top-level re-exports."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

import statorb
from statorb import (
    EphemerisContext,
    apply_eggl2020_debiasing_file,
    differential_correction,
    differential_correction_extended,
    ensemble_impact_probability,
    ephemeris_batch,
    estimate_joint_asteroid_masses,
    find_bplane_encounters,
    heliolinc_link_tracklets,
    hmc_orbit_sampler,
    impact_energy_megatons,
    lov_impact_probability,
    palermo_scale,
    predict_radar,
    propagate_batch,
    propagate_with_stt,
    smc_orbit_inversion,
    torino_scale,
    transform_elements,
    transport_gaussian_stt,
    valsecchi_circles,
)

ARCSEC_TO_RAD = math.pi / (180.0 * 3600.0)
AU_KM = 149_597_870.7
DAY_SEC = 86_400.0


def _keplerian_to_cart_ecl(
    a: float,
    e: float,
    inc_deg: float,
    om_deg: float,
    w_deg: float,
    m_deg: float,
    epoch_mjd_tt: float,
) -> np.ndarray:
    kep = np.array(
        [[a, e, math.radians(inc_deg), math.radians(om_deg), math.radians(w_deg), math.radians(m_deg)]],
        dtype=np.float64,
    )
    return transform_elements(kep, "keplerian", "cartesian", epoch_mjd_tt, frame="ecliptic")[0]


def _make_synthetic_obs(
    state_ecl: np.ndarray,
    epoch0_mjd_tt: float,
    obs_epochs_mjd_tt: np.ndarray,
    obs_code: str = "F51",
    sigma_arcsec: float = 0.2,
    dyn_model: str = "N",
    ctx: EphemerisContext | None = None,
    designation: str = "2026 TEST",
) -> dict:
    eph = ephemeris_batch(
        state_ecl.reshape(1, 6),
        epoch0_mjd_tt,
        18.0,
        0.15,
        obs_epochs_mjd_tt,
        obs_code,
        dyn_model=dyn_model,
        frame="ecliptic",
        ctx=ctx,
    )
    n = len(obs_epochs_mjd_tt)
    sig = sigma_arcsec * ARCSEC_TO_RAD
    return {
        "designation": designation,
        "epoch_mjd_tt": np.asarray(obs_epochs_mjd_tt, dtype=np.float64),
        "ra_rad": eph["ra_rad"][0].copy(),
        "dec_rad": eph["dec_rad"][0].copy(),
        "sigma_ra_rad": np.full(n, sig, dtype=np.float64),
        "sigma_dec_rad": np.full(n, sig, dtype=np.float64),
        "corr_ra_dec": np.zeros(n, dtype=np.float64),
        "obs_code": [obs_code] * n,
        "active": np.ones(n, dtype=bool),
    }


def test_v02_top_level_exports() -> None:
    """All v0.2 advanced bindings and statorb.data fetchers are exported at top level."""
    expected_symbols = [
        # v0.2 advanced Rust bindings
        "apply_eggl2020_debiasing_file",
        "propagate_with_stt",
        "transport_gaussian_stt",
        "predict_radar",
        "differential_correction_extended",
        "find_bplane_encounters",
        "valsecchi_circles",
        "lov_impact_probability",
        "ensemble_impact_probability",
        "palermo_scale",
        "torino_scale",
        "impact_energy_megatons",
        "heliolinc_link_tracklets",
        "smc_orbit_inversion",
        "hmc_orbit_sampler",
        "estimate_joint_asteroid_masses",
        # statorb.data re-exports
        "cache_dir",
        "default_context",
        "fetch_de440s",
        "fetch_sb441_n16",
        "fetch_obscodes",
        "fetch_iers_eop",
        "fetch_eggl2020_biases",
        "fetch_observations",
        "fetch_radar_observations",
        "fetch_horizons_state",
    ]
    for sym in expected_symbols:
        assert hasattr(statorb, sym), f"statorb missing export {sym}"
        assert sym in statorb.__all__, f"{sym} missing from statorb.__all__"


def test_ephemeris_context_eop_table(tmp_path: Path) -> None:
    """EphemerisContext accepts optional eop_path and applies DUT1 + polar motion."""
    # Authentic IERS finals2000A fixed-column lines (xp ~ 0.3", yp ~ 0.2", DUT1 = +0.500 s).
    eop_text = (
        "24 1 1 60310.00 I  0.300000 0.000050  0.200000 0.000050  I 0.5000000 0.0000050\n"
        "24 1 2 60311.00 I  0.300000 0.000050  0.200000 0.000050  I 0.5000000 0.0000050\n"
    )
    eop_file = tmp_path / "finals2000A.all"
    eop_file.write_text(eop_text, encoding="utf-8")

    ctx_plain = EphemerisContext.analytical()
    ctx_eop = EphemerisContext.analytical(eop_path=str(eop_file))

    assert ctx_plain.has_eop is False
    assert ctx_eop.has_eop is True

    mjd_utc = 60310.5
    geo_plain = ctx_plain.geocentric_observer_state("F51", mjd_utc, "UTC", "equatorial")
    geo_eop = ctx_eop.geocentric_observer_state("F51", mjd_utc, "UTC", "equatorial")

    # 0.5 s of Earth rotation at Haleakala latitude (~20.7 deg) shifts station by ~218 m.
    shift_m = float(np.linalg.norm(geo_eop[:3] - geo_plain[:3]) * AU_KM * 1000.0)
    assert 180.0 < shift_m < 260.0

    # Heliocentric observer_state carries the exact same topocentric EOP shift.
    helio_plain = ctx_plain.observer_state("F51", mjd_utc, "UTC", "equatorial")
    helio_eop = ctx_eop.observer_state("F51", mjd_utc, "UTC", "equatorial")
    helio_shift_m = float(np.linalg.norm(helio_eop[:3] - helio_plain[:3]) * AU_KM * 1000.0)
    assert abs(helio_shift_m - shift_m) < 1e-3


def test_apply_eggl2020_debiasing_file(tmp_path: Path) -> None:
    """apply_eggl2020_debiasing_file loads bias.dat and removes epoch-propagated catalog bias."""
    # Synthetic NSIDE=1 (12 HEALPix pixels) bias.dat for catalog 'q' (UCAC4).
    lines = ["! Synthetic Eggl 2020 bias table", "! q"]
    for _ in range(12):
        # dRA=+0.12", dDec=-0.08", dpmRA=+4.0 mas/yr, dpmDec=-2.0 mas/yr
        lines.append("  0.1200  -0.0800   4.0000  -2.0000")
    bias_path = tmp_path / "bias.dat"
    bias_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Exact epoch 10 Julian years after J2000.0 TT -> dRA = +0.16", dDec = -0.10".
    epoch_10yr = 51544.5 + 10.0 * 365.25
    ra0 = math.radians(120.0)
    dec0 = math.radians(30.0)
    obs_dict = {
        "designation": "2026 BIAS",
        "epoch_mjd_tt": np.array([epoch_10yr, epoch_10yr], dtype=np.float64),
        "ra_rad": np.array([ra0, ra0], dtype=np.float64),
        "dec_rad": np.array([dec0, dec0], dtype=np.float64),
        "sigma_ra_rad": np.array([0.2 * ARCSEC_TO_RAD, 0.2 * ARCSEC_TO_RAD]),
        "sigma_dec_rad": np.array([0.2 * ARCSEC_TO_RAD, 0.2 * ARCSEC_TO_RAD]),
        "obs_code": ["F51", "F51"],
        "catalog_code": ["UCAC4", "Gaia3"],
    }

    debiased = apply_eggl2020_debiasing_file(obs_dict, str(bias_path))
    expected_ra = ra0 - (0.160 * ARCSEC_TO_RAD) / math.cos(dec0)
    expected_dec = dec0 - (-0.100 * ARCSEC_TO_RAD)

    assert abs(float(debiased["ra_rad"][0]) - expected_ra) < 1e-14
    assert abs(float(debiased["dec_rad"][0]) - expected_dec) < 1e-14
    # Gaia3 is not in the table -> untouched.
    assert float(debiased["ra_rad"][1]) == pytest.approx(ra0, abs=1e-15)
    assert float(debiased["dec_rad"][1]) == pytest.approx(dec0, abs=1e-15)


def test_propagate_with_stt_and_gaussian_transport() -> None:
    """2nd-order STT propagation & Park-Scheeres Gaussian transport produce consistent moments."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    target = 60590.0
    state0 = _keplerian_to_cart_ecl(1.6, 0.32, 12.0, 45.0, 110.0, 25.0, epoch0)

    stt_res = propagate_with_stt(
        state0, epoch0, target, relativity=True, frame="ecliptic", tol=1e-11, ctx=ctx
    )
    assert stt_res["state"].shape == (6,)
    assert stt_res["stm"].shape == (6, 6)
    assert stt_res["stt"].shape == (6, 6, 6)
    assert stt_res["epoch_mjd_tt"] == pytest.approx(target)

    # Symmetry of 2nd-order tensor Psi_{i, a, b} == Psi_{i, b, a}.
    np.testing.assert_allclose(
        stt_res["stt"], np.swapaxes(stt_res["stt"], 1, 2), atol=1e-15, rtol=0.0
    )

    # Cross-check state and STM against IAS15 propagate_batch.
    ref_states, ref_stms = propagate_batch(
        state0.reshape(1, 6),
        epoch0,
        target,
        dyn_model="N",
        integrator="ias15",
        relativity=True,
        with_stm=True,
        frame="ecliptic",
        ctx=ctx,
    )
    np.testing.assert_allclose(stt_res["state"], ref_states[0], atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(stt_res["stm"], ref_stms[0], atol=1e-7, rtol=1e-6)

    # Transport a realistic Gaussian covariance via Park & Scheeres (2006).
    cov0 = np.diag([1e-8, 1e-8, 1e-8, 1e-12, 1e-12, 1e-12])
    mom = transport_gaussian_stt(stt_res["state"], stt_res["stm"], stt_res["stt"], cov0)
    assert mom["mean_shift"].shape == (6,)
    assert mom["mean_state"].shape == (6,)
    assert mom["cov_linear"].shape == (6, 6)
    assert mom["cov_stt"].shape == (6, 6)

    np.testing.assert_allclose(mom["mean_state"], stt_res["state"] + mom["mean_shift"], atol=1e-15)
    expected_lin = stt_res["stm"] @ cov0 @ stt_res["stm"].T
    np.testing.assert_allclose(mom["cov_linear"], expected_lin, rtol=1e-12, atol=1e-24)
    # 2nd-order STT term adds positive semi-definite variance correction.
    diff_cov = mom["cov_stt"] - mom["cov_linear"]
    np.testing.assert_allclose(diff_cov, diff_cov.T, atol=1e-22)
    assert np.all(np.diag(diff_cov) >= -1e-24)
    assert np.linalg.norm(mom["mean_shift"]) > 0.0


def test_predict_radar_delay_doppler_and_fd_consistency() -> None:
    """Radar delay, Doppler, Shapiro delay, and bistatic geometry are self-consistent."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    earth = ctx.body_state("Earth", epoch0, "TT", "ecliptic")
    r_hat = earth[:3] / np.linalg.norm(earth[:3])
    # NEO ~0.1 AU radially outward from Earth, receding.
    neo_state = np.concatenate(
        [
            earth[:3] + 0.1 * r_hat + np.array([0.0, 0.0, 0.004]),
            earth[3:] + 0.004 * r_hat + np.array([0.002, -0.002, 0.001]),
        ]
    )

    obs_delay = {
        "designation": "NEO-RADAR",
        "epoch_mjd_tt": epoch0,
        "kind": "delay_us",
        "freq_mhz": 2380.0,
        "tx_code": "253",
        "rx_code": "253",
    }
    pred = predict_radar(neo_state, epoch0, obs_delay, dyn_model="2", frame="ecliptic", ctx=ctx)

    expected_delay_us = 2.0 * 0.1 * AU_KM / 299_792.458 * 1e6
    assert abs(pred["delay_us"] - expected_delay_us) < 0.05 * expected_delay_us
    assert pred["value"] == pytest.approx(pred["delay_us"])
    assert 0.1 < pred["shapiro_us"] < 100.0
    assert pred["tau_up_days"] > 0.0 and pred["tau_down_days"] > 0.0
    assert pred["tx_epoch_mjd_tt"] < pred["bounce_epoch_mjd_tt"] < epoch0
    assert pred["doppler_hz"] < -1e4

    # Finite-difference check on round-trip delay rate vs analytical Doppler shift (bistatic 253 -> 256).
    dt = 2.0**-10
    obs_bi_p = {**obs_delay, "rx_code": "256", "kind": "doppler_hz", "epoch_mjd_tt": epoch0 + dt}
    obs_bi_m = {**obs_delay, "rx_code": "256", "kind": "doppler_hz", "epoch_mjd_tt": epoch0 - dt}
    obs_bi_0 = {**obs_delay, "rx_code": "256", "kind": "doppler_hz", "epoch_mjd_tt": epoch0}

    p0 = predict_radar(neo_state, epoch0, obs_bi_0, dyn_model="2", frame="ecliptic", ctx=ctx)
    pp = predict_radar(neo_state, epoch0, obs_bi_p, dyn_model="2", frame="ecliptic", ctx=ctx)
    pm = predict_radar(neo_state, epoch0, obs_bi_m, dyn_model="2", frame="ecliptic", ctx=ctx)
    dtau_dt_fd = ((pp["delay_us"] - pm["delay_us"]) / (86400.0 * 1e6)) / (2.0 * dt)
    doppler_fd = -(2380.0e6) * dtau_dt_fd
    assert abs(p0["doppler_hz"] - doppler_fd) < 0.05
    assert p0["value"] == pytest.approx(p0["doppler_hz"])


def test_differential_correction_extended_optical_radar_nongrav() -> None:
    """Extended (6+1) LSQ jointly fits optical astrometry, radar delay/Doppler, and Yarkovsky A2."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    earth = ctx.body_state("Earth", epoch0, "TT", "ecliptic")
    r_hat = earth[:3] / np.linalg.norm(earth[:3])
    true_state = np.concatenate(
        [
            earth[:3] + 0.12 * r_hat + np.array([0.01, -0.01, 0.008]),
            earth[3:] + 0.002 * r_hat + np.array([0.001, 0.002, -0.001]),
        ]
    )

    opt_epochs = epoch0 + np.linspace(-20.0, 20.0, 9)
    opt_obs = _make_synthetic_obs(
        true_state, epoch0, opt_epochs, obs_code="F51", sigma_arcsec=0.1, dyn_model="N", ctx=ctx
    )

    # Synthetic Goldstone delay & Doppler measurements at epoch0 and epoch0 + 2 d.
    radar_obs = []
    for t_r in (epoch0, epoch0 + 2.0):
        pred_d = predict_radar(
            true_state,
            epoch0,
            {"epoch_mjd_tt": t_r, "kind": "delay_us", "freq_mhz": 8560.0, "tx_code": "253", "rx_code": "253"},
            dyn_model="N",
            frame="ecliptic",
            ctx=ctx,
        )
        radar_obs.append(
            {
                "designation": "2026 TEST",
                "epoch_mjd_tt": t_r,
                "kind": "delay_us",
                "value": pred_d["delay_us"],
                "sigma": 1.0,
                "freq_mhz": 8560.0,
                "tx_code": "253",
                "rx_code": "253",
            }
        )
        radar_obs.append(
            {
                "designation": "2026 TEST",
                "epoch_mjd_tt": t_r,
                "kind": "doppler_hz",
                "value": pred_d["doppler_hz"],
                "sigma": 0.5,
                "freq_mhz": 8560.0,
                "tx_code": "253",
                "rx_code": "253",
            }
        )

    perturbed_init = true_state + np.array([2e-5, -1.5e-5, 1e-5, 1e-7, -1e-7, 5e-8])
    fit = differential_correction_extended(
        perturbed_init,
        epoch0,
        opt_obs,
        radar_obs=radar_obs,
        fit_a2=True,
        non_grav_model="yarkovsky",
        prior_non_grav_sigma=(0.0, 1e-10, 0.0),
        frame="ecliptic",
        outlier_rejection=True,
        max_iterations=20,
        ctx=ctx,
    )

    assert fit["converged"] is True
    assert fit["fitted_param_names"] == ["x", "y", "z", "vx", "vy", "vz", "A2"]
    assert fit["state"].shape == (6,)
    assert fit["non_grav"].shape == (3,)
    assert fit["covariance"].shape == (7, 7)
    assert fit["optical_residuals_ra_arcsec"].shape == (9,)
    assert fit["optical_residuals_dec_arcsec"].shape == (9,)
    assert fit["radar_residuals"].shape == (4,)
    assert fit["optical_active_mask"].shape == (9,)
    assert fit["radar_active_mask"].shape == (4,)
    assert fit["optical_rms_arcsec"] < 0.05
    assert fit["radar_rms_normalized"] < 0.5
    assert fit["chi2_total"] < 1.0
    np.testing.assert_allclose(fit["state"][:3], true_state[:3], atol=1e-7)
    assert abs(float(fit["non_grav"][1])) < 1e-11


def _build_earth_encounter_state(
    ctx: EphemerisContext,
    epoch0: float,
    t_ca: float,
    miss_km: float,
) -> np.ndarray:
    """Construct an ecliptic state at epoch0 that passes Earth at ~miss_km at t_ca."""
    earth_ca = ctx.body_state("Earth", t_ca, "TT", "ecliptic")
    r_e = earth_ca[:3]
    v_e = earth_ca[3:]
    # Choose a strongly hyperbolic relative velocity (~22 km/s >> v_esc at 4000 km).
    v_rel = np.array([0.008, 0.006, 0.008])  # ~22.2 km/s in AU/day
    # Perpendicular unit vector for miss offset (r_rel . v_rel = 0 at t_ca).
    perp = np.cross(v_rel, v_e)
    perp /= np.linalg.norm(perp)
    state_ca = np.concatenate([r_e + (miss_km / AU_KM) * perp, v_e + v_rel])
    # Back-propagate to epoch0 under exact N-body dynamics.
    states_back, _ = propagate_batch(
        state_ca.reshape(1, 6),
        t_ca,
        epoch0,
        dyn_model="N",
        integrator="ias15",
        relativity=True,
        with_stm=False,
        frame="ecliptic",
        ctx=ctx,
    )
    return states_back[0]


def test_bplane_encounters_and_valsecchi_circles() -> None:
    """B-plane close approach detection, covariance projection, and Valsecchi circles."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    t_ca = 60510.0
    state0 = _build_earth_encounter_state(ctx, epoch0, t_ca, miss_km=30_000.0)
    cov0 = np.diag([1e-10, 1e-10, 1e-10, 1e-14, 1e-14, 1e-14])

    encounters = find_bplane_encounters(
        state0,
        epoch0,
        epoch0 + 20.0,
        body="Earth",
        cov0=cov0,
        frame="ecliptic",
        relativity=True,
        ctx=ctx,
    )
    assert len(encounters) == 1
    enc = encounters[0]
    assert enc["body"] == "Earth"
    assert abs(enc["epoch_ca_mjd_tt"] - t_ca) < 0.05
    assert 25_000.0 < enc["r_ca_km"] < 35_000.0
    assert enc["b_km"] > enc["r_ca_km"]
    assert enc["capture_radius_km"] > enc["body_radius_km"]
    assert enc["sigma_xi_km"] > 0.0
    assert enc["sigma_zeta_km"] > 0.0
    assert 0.0 <= enc["linear_impact_probability"] <= 1.0

    # Verify right-handed orthonormal Valsecchi (2003) B-plane triad (xi, eta, zeta) = (T, S, R).
    s_hat, t_hat, r_hat = enc["s_hat"], enc["t_hat"], enc["r_hat"]
    np.testing.assert_allclose(np.cross(t_hat, s_hat), r_hat, atol=1e-12)
    assert abs(float(np.linalg.norm(s_hat)) - 1.0) < 1e-12
    assert abs(float(np.dot(s_hat, t_hat))) < 1e-12

    # Valsecchi resonant return circles.
    earth_ca = ctx.body_state("Earth", enc["epoch_ca_mjd_tt"], "TT", "ecliptic")
    circles = valsecchi_circles(enc, earth_ca[3:], [(1, 1), (2, 1), (3, 2), (4, 3), (7, 6)])
    assert len(circles) >= 1
    for c in circles:
        assert c["k"] >= 1 and c["h"] >= 1
        assert c["r_km"] > 0.0
        assert c["min_distance_km"] >= 0.0
        assert c["reachable"] is True


def test_impact_probabilities_and_hazard_scales() -> None:
    """LOV impact probability, ensemble impact probability, Palermo, Torino, and energy."""
    # Standalone planetary defense hazard scales.
    diam_m, energy_mt = impact_energy_megatons(20.0, 15.0)
    assert 200.0 < diam_m < 600.0
    assert energy_mt > 100.0
    ps = palermo_scale(1e-3, 10.0, energy_mt)
    assert math.isfinite(ps)
    assert torino_scale(0.0, energy_mt) == 0
    assert torino_scale(1.0, 500.0) == 9
    assert torino_scale(1.0, 1e6) == 10

    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    t_ca = 60505.0
    to_epoch = t_ca + 2.0
    # Realistic imminent impactor: nominal r_ca = 10,000 km along Z, v_inf ~ 12 km/s,
    # with 15,000 km 1-sigma uncertainty along Z crossing Earth's capture disk (~8,700 km).
    earth_ca = ctx.body_state("Earth", t_ca, "TT", "ecliptic")
    vp_hat = earth_ca[3:] / np.linalg.norm(earth_ca[3:])
    p_hat = np.array([0.0, 0.0, 1.0])
    q_hat = np.cross(vp_hat, p_hat)
    q_hat /= np.linalg.norm(q_hat)
    v_inf_km_s = 12.0
    mu_earth_km3_s2 = 398_600.435_436
    r_ca_km = 10_000.0
    v_ca_km_s = math.sqrt(v_inf_km_s**2 + 2.0 * mu_earth_km3_s2 / r_ca_km)
    state_ca = np.concatenate(
        [
            earth_ca[:3] + p_hat * (r_ca_km / AU_KM),
            earth_ca[3:] + q_hat * (v_ca_km_s / (AU_KM / DAY_SEC)),
        ]
    )
    state0 = propagate_batch(
        state_ca.reshape(1, 6),
        t_ca,
        epoch0,
        dyn_model="N",
        integrator="ias15",
        relativity=True,
        with_stm=False,
        frame="ecliptic",
        ctx=ctx,
    )[0][0]

    sig_lov_au = 15_000.0 / AU_KM
    sig_trans_au = 1_500.0 / AU_KM
    sig_v_au_day = 1e-4 / (AU_KM / DAY_SEC)
    cov0 = np.diag(
        [
            sig_trans_au**2,
            sig_trans_au**2,
            sig_lov_au**2,
            sig_v_au_day**2,
            sig_v_au_day**2,
            sig_v_au_day**2,
        ]
    )

    lov_res = lov_impact_probability(
        state0,
        cov0,
        epoch0,
        to_epoch,
        body="Earth",
        abs_mag_h=21.0,
        n_sigma=21,
        sigma_max=4.0,
        frame="ecliptic",
        ctx=ctx,
    )
    assert 0.05 < lov_res["cumulative_ip"] < 0.85
    assert lov_res["impact_probability"] == pytest.approx(lov_res["cumulative_ip"])
    assert lov_res["min_distance_km"] < 12_000.0
    assert lov_res["diameter_m"] > 0.0
    assert lov_res["energy_megatons"] > 0.0
    assert len(lov_res["virtual_impactors"]) >= 1

    # Ensemble impact probability on a 24-clone cloud drawn from cov0.
    rng = np.random.default_rng(2028)
    n_clones = 24
    chol = np.linalg.cholesky(cov0)
    clones = state0.reshape(1, 6) + (rng.standard_normal((n_clones, 6)) @ chol.T)
    ens_dict = {
        "designation": "2026 IMP",
        "frame": "ecliptic",
        "states": clones,
        "epoch_mjd_tt": epoch0,
        "weights": np.full(n_clones, 1.0 / n_clones),
    }
    ens_res = ensemble_impact_probability(
        ens_dict, to_epoch, body="Earth", abs_mag_h=21.0, ctx=ctx
    )
    assert ens_res["n_samples"] == n_clones
    assert ens_res["n_impacts"] > 0
    assert 0.0 < ens_res["impact_probability"] <= 1.0
    assert ens_res["ci95_lower"] <= ens_res["impact_probability"] <= ens_res["ci95_upper"]
    assert ens_res["max_torino"] == ens_res["torino_scale"]


def test_heliolinc_link_tracklets() -> None:
    """HelioLinC3D links 3 synthetic two-body survey tracklets into a verified orbit."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    # Main-belt asteroid near r ~ 2.4 AU.
    true_state = _keplerian_to_cart_ecl(2.4, 0.08, 6.0, 80.0, 40.0, 20.0, epoch0)

    tracklets = []
    for k, day_offset in enumerate((-4.0, 0.0, 4.0)):
        t_pair = np.array([epoch0 + day_offset, epoch0 + day_offset + 1.0 / 24.0])
        trk = _make_synthetic_obs(
            true_state,
            epoch0,
            t_pair,
            obs_code="X05",
            sigma_arcsec=0.1,
            dyn_model="2",
            ctx=ctx,
            designation=f"TRK_{k}",
        )
        tracklets.append(trk)

    linkages = heliolinc_link_tracklets(
        tracklets,
        ref_epoch_mjd_tt=epoch0,
        r_shells_au=[2.1, 2.3, 2.5, 2.7],
        rdot_shells_au_day=[-0.004, 0.0, 0.004],
        cluster_radius_rad=0.015,
        velocity_tol_au_day=0.005,
        min_tracklets=3,
        max_rms_arcsec=2.5,
        ctx=ctx,
    )
    assert len(linkages) >= 1
    best = linkages[0]
    assert best["tracklet_ids"] == [0, 1, 2]
    assert best["state"].shape == (6,)
    assert best["epoch_mjd_tt"] == pytest.approx(epoch0)
    assert best["rms_arcsec"] < 2.5
    assert best["chi2"] >= 0.0
    assert best["shell_r_au"] > 0.0


def test_smc_and_hmc_orbit_samplers() -> None:
    """Tempered SMC and Cholesky-preconditioned HMC sample a 6D orbit posterior."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    true_state = _keplerian_to_cart_ecl(2.3, 0.12, 8.0, 110.0, 75.0, 40.0, epoch0)
    obs_epochs = epoch0 + np.linspace(0.0, 30.0, 8)
    obs_dict = _make_synthetic_obs(
        true_state, epoch0, obs_epochs, obs_code="F51", sigma_arcsec=0.3, dyn_model="2", ctx=ctx
    )

    # First obtain MAP state and covariance via differential correction in ecliptic frame.
    fit = differential_correction(
        true_state + np.array([1e-5, -1e-5, 1e-5, 1e-7, 1e-7, -1e-7]),
        epoch0,
        obs_dict,
        dyn_model="2",
        frame="ecliptic",
        ctx=ctx,
    )
    assert fit["converged"] is True

    # Build an initial prior cloud around the MAP for SMC.
    rng = np.random.default_rng(123)
    n_init = 48
    chol = np.linalg.cholesky(fit["covariance"] + np.eye(6) * 1e-18)
    init_states = fit["state"].reshape(1, 6) + (rng.standard_normal((n_init, 6)) @ chol.T) * 2.0
    init_ens = {
        "designation": "2026 SMC",
        "frame": "ecliptic",
        "states": init_states,
        "epoch_mjd_tt": epoch0,
        "weights": np.full(n_init, 1.0 / n_init),
    }

    smc_res = smc_orbit_inversion(
        init_ens,
        obs_dict,
        n_particles=48,
        ess_ratio=0.6,
        mcmc_steps=3,
        max_stages=20,
        dyn_model="2",
        seed=42,
        ctx=ctx,
    )
    assert math.isfinite(smc_res["log_evidence"])
    assert smc_res["n_stages"] >= 1
    assert smc_res["betas"][0] == pytest.approx(0.0)
    assert smc_res["betas"][-1] == pytest.approx(1.0)
    assert smc_res["final_ess"] > 1.0
    assert smc_res["ensemble"]["states"].shape == (48, 6)

    # HMC sampler preconditioned on the differential correction covariance.
    hmc_res = hmc_orbit_sampler(
        fit["state"],
        fit["covariance"],
        epoch0,
        obs_dict,
        n_samples=40,
        n_warmup=20,
        n_leapfrog=6,
        step_size=0.3,
        target_accept=0.65,
        dyn_model="2",
        frame="ecliptic",
        seed=42,
        ctx=ctx,
    )
    assert hmc_res["ensemble"]["states"].shape == (40, 6)
    assert 0.0 < hmc_res["acceptance_rate"] <= 1.0
    assert hmc_res["adapted_step_size"] > 0.0
    assert hmc_res["ess_min"] > 0.0


def test_estimate_joint_asteroid_masses() -> None:
    """Joint multi-perturber Schur-complement LM + profiled MCMC returns valid posteriors."""
    ctx = EphemerisContext.analytical()
    epoch0 = 60500.0
    # Ceres-like perturber and a main-belt test asteroid passing nearby.
    pert_state = _keplerian_to_cart_ecl(2.77, 0.075, 10.6, 80.3, 73.6, 30.0, epoch0)
    test_state = pert_state + np.array([0.008, 0.004, -0.002, -0.0005, 0.0008, 0.0002])

    obs_epochs = epoch0 + np.linspace(-30.0, 30.0, 8)
    obs_dict = _make_synthetic_obs(
        test_state,
        epoch0,
        obs_epochs,
        obs_code="F51",
        sigma_arcsec=0.05,
        dyn_model="N",
        ctx=ctx,
        designation="TEST_AST_1",
    )

    perturbers = [
        {
            "name": "Ceres-like",
            "initial_state": pert_state,
            "epoch_mjd_tt": epoch0,
            "frame": "ecliptic",
            "initial_mass_solar": 4.7e-10,
            "prior_mass_mean": 4.7e-10,
            "prior_mass_sigma": 2.0e-10,
        }
    ]
    datasets = [
        {
            "designation": "TEST_AST_1",
            "initial_state": test_state,
            "epoch_mjd_tt": epoch0,
            "frame": "ecliptic",
            "observations": obs_dict,
        }
    ]

    res = estimate_joint_asteroid_masses(
        perturbers,
        datasets,
        max_lm_iterations=10,
        run_mcmc=True,
        n_chains=2,
        n_samples_per_chain=30,
        n_burnin=15,
        seed=42,
        ctx=ctx,
    )

    assert res["perturber_names"] == ["Ceres-like"]
    assert res["map_masses_solar"].shape == (1,)
    assert res["map_mass_sigmas_solar"].shape == (1,)
    assert res["mass_covariance"].shape == (1, 1)
    assert res["test_asteroid_states"].shape == (1, 6)
    assert res["per_asteroid_chi2"].shape == (1,)
    assert res["mcmc_mass_samples"].shape == (60, 1)
    assert res["mcmc_mass_means"].shape == (1,)
    assert res["mcmc_mass_stds"].shape == (1,)
    assert res["r_hat"].shape == (1,)
    assert res["map_masses_solar"][0] > 0.0
    assert res["map_mass_sigmas_solar"][0] > 0.0
    assert math.isfinite(res["total_chi2"])
    assert math.isfinite(res["reduced_chi2"])
    assert 0.0 <= res["acceptance_rate"] <= 1.0
