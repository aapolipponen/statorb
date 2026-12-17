"""Comprehensive test suite for the native statorb Python API, inversion algorithms, I/O, and CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys

from pathlib import Path

import numpy as np
import pytest

import statorb

_ROOT = Path(__file__).resolve().parent.parent
_PARENT = _ROOT.parent
OBSCODE_PATH = str(_PARENT / "data" / "OBSCODE.dat")
K08K42V_LSL_PATH = str(_ROOT / "tests" / "fixtures" / "K08K42V_lsl.mpc")
K08K42V_RANGING_PATH = str(_ROOT / "tests" / "fixtures" / "K08K42V_ranging.mpc")
OORB_CONF_PATH = str(_PARENT / "main" / "oorb.conf")
DE440S_PATH = str(_ROOT / "data" / "de440s.bsp")

# Self-contained 3-observation MPC80 tracklet (Maunakea 568, in built-in catalog)
# so standalone CI runs without the parent legacy Fortran repository.
_INLINE_MPC80_SAMPLE = (
    "     K08K42V* C2008 05 31.35234 16 54 34.36 +19 22 53.0          23.7 r EO002568\n"
    "     K08K42V  C2008 05 31.39302 16 54 34.02 +19 22 54.6          23.7 r EO002568\n"
    "     K08K42V  C2008 05 31.43442 16 54 33.68 +19 22 56.0          23.8 r EO002568\n"
)


@pytest.fixture(scope="module")
def ctx() -> statorb.EphemerisContext:
    obscode = OBSCODE_PATH if os.path.isfile(OBSCODE_PATH) else None
    return statorb.EphemerisContext.analytical(obscode_path=obscode)


def _make_synthetic_obs(
    state_ecl: np.ndarray,
    epoch_tt: float,
    obs_epochs_tt: np.ndarray,
    obs_code: str,
    ctx: statorb.EphemerisContext,
    dyn_model: str = "2",
    sigma_arcsec: float = 0.2,
    noise_seed: int | None = None,
    designation: str = "2024 TEST",
) -> dict:
    eph = statorb.ephemeris_batch(
        state_ecl.reshape(1, 6),
        epoch_tt,
        18.0,
        0.15,
        obs_epochs_tt,
        obs_code,
        dyn_model=dyn_model,
        frame="ecliptic",
        ctx=ctx,
    )
    ra = eph["ra_rad"][0].copy()
    dec = eph["dec_rad"][0].copy()
    sig_rad = np.deg2rad(sigma_arcsec / 3600.0)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        ra = (ra + rng.normal(0.0, sig_rad, size=ra.shape) / np.cos(dec)) % (2.0 * np.pi)
        dec = dec + rng.normal(0.0, sig_rad, size=dec.shape)
    m = len(obs_epochs_tt)
    return {
        "designation": designation,
        "epoch_mjd_tt": np.asarray(obs_epochs_tt, dtype=np.float64),
        "ra_rad": ra,
        "dec_rad": dec,
        "sigma_ra_rad": np.full(m, sig_rad, dtype=np.float64),
        "sigma_dec_rad": np.full(m, sig_rad, dtype=np.float64),
        "corr_ra_dec": np.zeros(m, dtype=np.float64),
        "obs_code": [obs_code] * m,
        "active": np.ones(m, dtype=bool),
    }


def test_version_and_cite(capsys: pytest.CaptureFixture[str]) -> None:
    assert statorb.__version__ == "0.2.0"
    bib = statorb.cite(print_bibtex=True)
    captured = capsys.readouterr().out
    assert "Granvik" in bib
    assert "Virtanen" in bib
    assert "Muinonen" in bib
    assert "Rein" in bib
    assert "10.1111/j.1365-2966.2006.10168.x" in bib
    assert "10.1111/j.1365-2966.2006.10156.x" not in bib
    assert "10.1111/j.1365-2966.2006.10144.x" not in bib
    assert "10.1111/j.1945-5100.2009.tb01999.x" in bib
    assert "10.1051/0004-6361/201935608" in bib
    assert "Asteroid mass estimation with the robust adaptive Metropolis algorithm" in bib
    assert "statorb" in captured


def test_ephemeris_context_states(ctx: statorb.EphemerisContext) -> None:
    assert not ctx.is_spk
    assert ctx.observatory_count >= 11
    assert ctx.has_observatory("500")
    assert ctx.has_observatory("568")

    earth_ecl = ctx.body_state("Earth", 60000.0, timescale="TT", frame="ecliptic")
    assert earth_ecl.shape == (6,)
    assert 0.98 < np.linalg.norm(earth_ecl[:3]) < 1.02

    jup_eq = ctx.body_state("Jupiter", 60000.0, timescale="TDB", frame="equatorial")
    assert 4.8 < np.linalg.norm(jup_eq[:3]) < 5.5

    obs_500 = ctx.observer_state("500", 60000.0, timescale="UTC", frame="equatorial")
    obs_568 = ctx.observer_state("568", 60000.0, timescale="UTC", frame="equatorial")
    # Topocentric offset should be roughly Earth's radius (~4.26e-5 AU)
    diff_au = np.linalg.norm(obs_568[:3] - obs_500[:3])
    assert 3.5e-5 < diff_au < 4.5e-5


def test_time_conversions() -> None:
    mjd_utc = statorb.iso_to_mjd("2024-05-12T12:00:00.000000Z", scale="UTC")
    assert abs(mjd_utc - 60442.5) < 1e-10

    mjd_tt = statorb.convert_epoch(mjd_utc, "UTC", "TT")
    # TT - UTC = 37 + 32.184 = 69.184 s in 2024
    assert abs((mjd_tt - mjd_utc) * 86400.0 - 69.184) < 1e-6

    mjd_tai = statorb.convert_epoch(mjd_tt, "TT", "TAI")
    assert abs((mjd_tt - mjd_tai) * 86400.0 - 32.184) < 1e-6

    mjd_tdb = statorb.convert_epoch(mjd_tt, "TT", "TDB")
    assert abs((mjd_tdb - mjd_tt) * 86400.0) < 0.003

    iso_back = statorb.mjd_to_iso(mjd_tt, scale="TT")
    assert iso_back == "2024-05-12T12:00:00.000000Z"


def test_element_transformations_and_jacobians() -> None:
    epoch = 60000.0
    kep = np.array(
        [
            [2.766, 0.079, np.deg2rad(10.59), np.deg2rad(80.3), np.deg2rad(73.6), np.deg2rad(162.7)],
            [1.458, 0.223, np.deg2rad(10.83), np.deg2rad(304.3), np.deg2rad(178.8), np.deg2rad(45.0)],
        ],
        dtype=np.float64,
    )

    for target_type in ("cartesian", "cometary", "equinoctial", "delaunay", "poincare"):
        transformed = statorb.transform_elements(kep, "keplerian", target_type, epoch)
        assert transformed.shape == (2, 6)
        back = statorb.transform_elements(transformed, target_type, "keplerian", epoch)
        np.testing.assert_allclose(back, kep, rtol=1e-10, atol=1e-10)

    # Analytical Jacobian inverse identity: J(cart->kep) @ J(kep->cart) = I_6
    cart0 = statorb.transform_elements(kep[:1], "keplerian", "cartesian", epoch)[0]
    j_ck = statorb.jacobian_elements(kep[0], "keplerian", "cartesian", epoch)
    j_kc = statorb.jacobian_elements(cart0, "cartesian", "keplerian", epoch)
    np.testing.assert_allclose(j_kc @ j_ck, np.eye(6), atol=1e-10)

    # Cometary Jacobian round-trip
    com0 = statorb.transform_elements(kep[:1], "keplerian", "cometary", epoch)[0]
    j_cc = statorb.jacobian_elements(com0, "cometary", "cartesian", epoch)
    j_comc = statorb.jacobian_elements(cart0, "cartesian", "cometary", epoch)
    np.testing.assert_allclose(j_comc @ j_cc, np.eye(6), atol=1e-10)


def test_propagation_2body_nbody_and_stm(ctx: statorb.EphemerisContext) -> None:
    epoch0 = 60000.0
    epoch1 = 60060.0
    kep = np.array(
        [
            [2.3, 0.15, np.deg2rad(8.0), np.deg2rad(120.0), np.deg2rad(45.0), np.deg2rad(30.0)],
            [1.6, 0.25, np.deg2rad(12.0), np.deg2rad(210.0), np.deg2rad(90.0), np.deg2rad(180.0)],
        ],
        dtype=np.float64,
    )
    cart0 = statorb.transform_elements(kep, "keplerian", "cartesian", epoch0)

    # 2-body forward + backward round-trip with STM
    cart1_2b, stm_2b = statorb.propagate_batch(
        cart0, epoch0, epoch1, dyn_model="2", with_stm=True, ctx=ctx
    )
    assert cart1_2b.shape == (2, 6)
    assert stm_2b is not None and stm_2b.shape == (2, 6, 6)
    cart_back_2b, _ = statorb.propagate_batch(
        cart1_2b, epoch1, epoch0, dyn_model="2", with_stm=False, ctx=ctx
    )
    np.testing.assert_allclose(cart_back_2b, cart0, atol=1e-12)

    # Symplectic determinant of 2-body STM must be 1
    for i in range(2):
        assert abs(np.linalg.det(stm_2b[i]) - 1.0) < 1e-10

    # N-body IAS15 vs Bulirsch-Stoer agreement + reversibility
    cart1_ias, stm_ias = statorb.propagate_batch(
        cart0, epoch0, epoch1, dyn_model="N", integrator="ias15", with_stm=True, ctx=ctx
    )
    cart1_bs, _ = statorb.propagate_batch(
        cart0, epoch0, epoch1, dyn_model="N", integrator="bulirsch-stoer", with_stm=False, ctx=ctx
    )
    assert stm_ias is not None and stm_ias.shape == (2, 6, 6)
    np.testing.assert_allclose(cart1_ias, cart1_bs, atol=1e-10)

    cart_back_ias, _ = statorb.propagate_batch(
        cart1_ias, epoch1, epoch0, dyn_model="N", integrator="ias15", ctx=ctx
    )
    np.testing.assert_allclose(cart_back_ias, cart0, atol=1e-11)


def test_ephemeris_and_covariance_batch(ctx: statorb.EphemerisContext) -> None:
    epoch0 = 60000.0
    kep = np.array(
        [[2.5, 0.12, np.deg2rad(5.0), np.deg2rad(60.0), np.deg2rad(110.0), np.deg2rad(20.0)]],
        dtype=np.float64,
    )
    cart0 = statorb.transform_elements(kep, "keplerian", "cartesian", epoch0)
    obs_epochs = np.array([60000.0, 60005.0, 60010.0])

    eph = statorb.ephemeris_batch(
        cart0, epoch0, [15.0], [0.15], obs_epochs, "568", dyn_model="N", ctx=ctx
    )
    expected_keys = {
        "ra_rad",
        "dec_rad",
        "dra_dt_rad_day",
        "ddec_dt_rad_day",
        "delta_au",
        "r_helio_au",
        "phase_angle_rad",
        "solar_elongation_rad",
        "v_mag",
        "light_time_days",
    }
    assert expected_keys.issubset(eph.keys())
    for k in expected_keys:
        assert eph[k].shape == (1, 3)
        assert np.all(np.isfinite(eph[k]))

    cov = np.diag([1e-10, 1e-10, 1e-10, 1e-14, 1e-14, 1e-14]).reshape(1, 6, 6)
    eph_cov = statorb.ephemeris_covariance_batch(
        cart0, cov, epoch0, [15.0], [0.15], obs_epochs, "568", dyn_model="N", ctx=ctx
    )
    for key in (
        "sigma_ra_cos_dec_rad",
        "sigma_dec_rad",
        "corr_ra_dec",
        "semi_major_rad",
        "semi_minor_rad",
        "pos_angle_rad",
    ):
        assert eph_cov[key].shape == (1, 3)
        assert np.all(np.isfinite(eph_cov[key]))
    assert np.all(eph_cov["semi_major_rad"] >= eph_cov["semi_minor_rad"])
    assert np.all(eph_cov["semi_minor_rad"] > 0.0)


def test_io_mpc_ades_gaia_catalogs_and_veres2017() -> None:
    # Real K08K42V_lsl.mpc & K08K42V_ranging.mpc (guarded for standalone CI)
    if os.path.isfile(K08K42V_LSL_PATH):
        sets_lsl = statorb.parse_mpc80_file(K08K42V_LSL_PATH)
        assert len(sets_lsl) == 1
        obs_sample = sets_lsl[0]
        assert obs_sample["designation"] == "2008 KV42"
        assert len(obs_sample["epoch_mjd_tt"]) == 15
    else:
        sets_inline = statorb.parse_mpc80(_INLINE_MPC80_SAMPLE)
        assert len(sets_inline) == 1
        obs_sample = sets_inline[0]
        assert obs_sample["designation"] == "2008 KV42"
        assert len(obs_sample["epoch_mjd_tt"]) == 3

    if os.path.isfile(K08K42V_RANGING_PATH):
        sets_rng = statorb.parse_mpc80_file(K08K42V_RANGING_PATH)
        assert len(sets_rng) == 1
        assert len(sets_rng[0]["epoch_mjd_tt"]) == 3

    n_sample = len(obs_sample["epoch_mjd_tt"])

    # MPC80 round-trip
    mpc_text = statorb.write_mpc80(obs_sample)
    re_mpc = statorb.parse_mpc80(mpc_text)
    assert len(re_mpc) == 1
    assert len(re_mpc[0]["epoch_mjd_tt"]) == n_sample
    np.testing.assert_allclose(re_mpc[0]["ra_rad"], obs_sample["ra_rad"], atol=1e-6)
    np.testing.assert_allclose(re_mpc[0]["dec_rad"], obs_sample["dec_rad"], atol=1e-6)

    # ADES PSV & XML round-trips
    psv = statorb.write_ades_psv(obs_sample)
    re_psv = statorb.parse_ades_psv(psv)
    assert len(re_psv) == 1
    np.testing.assert_allclose(re_psv[0]["ra_rad"], obs_sample["ra_rad"], atol=1e-7)

    xml = statorb.write_ades_xml(obs_sample)
    re_xml = statorb.parse_ades_xml(xml)
    assert len(re_xml) == 1
    np.testing.assert_allclose(re_xml[0]["dec_rad"], obs_sample["dec_rad"], atol=1e-7)

    # Veres et al. (2017) weighting
    weighted = statorb.apply_veres2017_weights(obs_sample)
    assert weighted["sigma_ra_rad"].shape == (n_sample,)
    assert np.all(weighted["sigma_ra_rad"] > 0.0)

    # Gaia DR4 CSV parsing
    gaia_csv = (
        "number_mp,denomination,epoch_utc,ra,dec,ra_error_random,dec_error_random,"
        "ra_dec_corr_random,ra_error_systematic,dec_error_systematic,ra_dec_corr_systematic,"
        "g_mag,x_gaia,y_gaia,z_gaia\n"
        "1,ceres,2450.5,123.456789,-12.345678,3.0,4.0,0.5,4.0,3.0,-0.25,7.45,0.51,-0.78,-0.34\n"
    )
    gaia_sets = statorb.parse_gaia_csv(gaia_csv)
    assert len(gaia_sets) == 1
    assert gaia_sets[0]["designation"] == "1"
    assert abs(gaia_sets[0]["corr_ra_dec"][0] - 0.12) < 1e-9

    # MPCORB parsing
    mpcorb_line = (
        "MPCORB Header\n"
        "---------------------------------------------------------------------------------------------------\n"
        f"{'00001':<7} {3.34:5.2f} {0.12:5.2f} {'K2555':5} {162.68626:9.5f}  {73.59769:9.5f}  "
        f"{80.30553:9.5f}  {10.59407:9.5f}  {0.0789123:9.7f}  {0.21429712:10.8f}  {2.7661234:10.7f}\n"
    )
    mpcorb_orbs = statorb.parse_mpcorb(mpcorb_line)
    assert len(mpcorb_orbs) == 1
    assert mpcorb_orbs[0]["id"] == "1"
    assert mpcorb_orbs[0]["element_type"] == "keplerian"
    assert abs(mpcorb_orbs[0]["elements"][0] - 2.7661234) < 1e-7

    # DES orbit parsing
    des_text = (
        "!!OID FORMAT q e i node argperi t_p H t_0 INDEX N_PAR MOID COMPCODE\n"
        "2008_KV42 COM 21.17 0.493 103.45 260.98 133.21 54600.0 8.8 54617.0 1 6 -1 statorb\n"
    )
    des_orbs = statorb.parse_des_orbits(des_text)
    assert len(des_orbs) == 1
    assert des_orbs[0]["element_type"] == "cometary"

    # Real oorb.conf parsing
    if os.path.isfile(OORB_CONF_PATH):
        with open(OORB_CONF_PATH, "r", encoding="utf-8") as fh:
            conf = statorb.parse_oorb_conf(fh.read())
        assert conf["element_type_out"] == "cartesian"
        assert conf["pp.G"] == "0.15"


def test_lambert_solver() -> None:
    epoch0 = 60000.0
    dt = 40.0
    kep = np.array([[2.2, 0.18, np.deg2rad(7.0), np.deg2rad(50.0), np.deg2rad(100.0), np.deg2rad(15.0)]])
    c0 = statorb.transform_elements(kep, "keplerian", "cartesian", epoch0)[0]
    c1, _ = statorb.propagate_batch(c0.reshape(1, 6), epoch0, epoch0 + dt, dyn_model="2")
    sols = statorb.solve_lambert(c0[:3], c1[0, :3], dt, prograde=True, multi_rev=0)
    assert len(sols) >= 1
    v1, v2 = sols[0]
    np.testing.assert_allclose(v1, c0[3:6], atol=1e-10)
    np.testing.assert_allclose(v2, c1[0, 3:6], atol=1e-10)


def test_full_inversion_pipeline_synthetic_and_real_k08k42v(ctx: statorb.EphemerisContext) -> None:
    # 1. Synthetic main-belt asteroid: Statistical Ranging -> LSL -> VoV -> Cov Sampling -> Simplex -> Linking
    epoch0 = 60000.0
    kep_true = np.array(
        [[2.4, 0.14, np.deg2rad(6.0), np.deg2rad(85.0), np.deg2rad(130.0), np.deg2rad(40.0)]]
    )
    state_ecl_true = statorb.transform_elements(kep_true, "keplerian", "cartesian", epoch0, frame="ecliptic")[0]
    state_eq_true = statorb.transform_elements(
        state_ecl_true.reshape(1, 6), "cartesian", "cartesian", epoch0, frame="ecliptic"
    )[0]
    # Rotate ecliptic -> equatorial via transform through keplerian with frame="equatorial"
    state_eq_true = statorb.transform_elements(kep_true, "keplerian", "cartesian", epoch0, frame="equatorial")[0]

    # 12 observations spanning 24 days
    obs_epochs = np.linspace(epoch0, epoch0 + 24.0, 12)
    obs = _make_synthetic_obs(
        state_ecl_true, epoch0, obs_epochs, "568", ctx, dyn_model="2", sigma_arcsec=0.1, noise_seed=123
    )

    # Statistical ranging (on first 6 observations)
    obs_short = {
        k: (v[:6] if isinstance(v, (list, np.ndarray)) else v)
        for k, v in obs.items()
    }
    ens = statorb.statistical_ranging(
        obs_short,
        target_epoch_mjd_tt=epoch0,
        method="automatic",
        n_samples=200,
        max_trials=40000,
        n_iterations=3,
        rho1_min=0.5,
        rho1_max=5.0,
        dchi2_max=30.0,
        dyn_model="2",
        seed=42,
        ctx=ctx,
    )
    assert ens["states"].shape[0] > 20
    assert ens["states"].shape[1] == 6
    assert ens["keplerian"].shape == ens["states"].shape
    assert np.isclose(np.sum(ens["weights"]), 1.0, atol=1e-6)
    assert np.isfinite(ens["best_chi2"])

    # Differential correction (LSL) from perturbed initial guess
    init_eq = state_eq_true + np.array([1e-3, -1e-3, 5e-4, 1e-5, -1e-5, 5e-6])
    fit = statorb.differential_correction(
        init_eq,
        epoch0,
        obs,
        dyn_model="2",
        frame="equatorial",
        outlier_rejection=True,
        max_iterations=40,
        ctx=ctx,
    )
    assert fit["converged"]
    assert fit["rms_arcsec"] < 0.35
    assert fit["covariance"].shape == (6, 6)
    assert np.all(fit["active_mask"])
    # Check statistical consistency (Mahalanobis distance in 6D) and physical proximity
    diff = fit["state"] - state_eq_true
    mahal_sq = float(diff @ np.linalg.solve(fit["covariance"], diff))
    assert mahal_sq < 25.0
    np.testing.assert_allclose(fit["state"][:3], state_eq_true[:3], atol=5e-3)

    # Noiseless observations recover the exact state to < 1e-8 AU
    obs_clean = _make_synthetic_obs(
        state_ecl_true, epoch0, obs_epochs, "568", ctx, dyn_model="2", sigma_arcsec=0.1, noise_seed=None
    )
    fit_clean = statorb.differential_correction(
        init_eq, epoch0, obs_clean, dyn_model="2", frame="equatorial", ctx=ctx
    )
    assert fit_clean["converged"]
    assert fit_clean["rms_arcsec"] < 1e-5
    np.testing.assert_allclose(fit_clean["state"], state_eq_true, atol=1e-7)

    # Volume of Variation (VoV)
    vov = statorb.volume_of_variation(
        fit["state"],
        fit["covariance"],
        fit["epoch_mjd_tt"],
        obs,
        n_points=25,
        dchi2_max=9.0,
        auto_scale=True,
        dyn_model="2",
        ctx=ctx,
    )
    assert vov["states"].shape[0] >= 5
    assert vov["states"].shape[1] == 6

    # Covariance Sampling (Gaussian & Uniform)
    cs_g = statorb.covariance_sampling(
        fit["state"],
        fit["covariance"],
        fit["epoch_mjd_tt"],
        obs,
        n_samples=100,
        mode="gaussian",
        dyn_model="2",
        seed=7,
        ctx=ctx,
    )
    assert cs_g["states"].shape == (100, 6)
    cs_u = statorb.covariance_sampling(
        fit["state"],
        fit["covariance"],
        fit["epoch_mjd_tt"],
        obs,
        n_samples=80,
        mode="uniform",
        dyn_model="2",
        seed=8,
        ctx=ctx,
    )
    assert cs_u["states"].shape == (80, 6)

    # Simplex Optimization
    simp = statorb.simplex_optimize(
        state_eq_true + np.array([1e-4, -1e-4, 1e-4, 1e-6, -1e-6, 1e-6]),
        epoch0,
        obs,
        dyn_model="2",
        max_evals=1500,
        ctx=ctx,
    )
    assert simp["rms_arcsec"] < 0.5
    assert np.isfinite(simp["chi2"])

    # Ephemeris Linking (ensemble from first 6 obs linked against remaining 6 obs)
    obs_tracklet_b = {
        k: (v[6:] if isinstance(v, (list, np.ndarray)) else v)
        for k, v in obs.items()
    }
    ephem_link = statorb.ephemeris_linking(cs_g, obs_tracklet_b, dyn_model="2", ctx=ctx)
    assert ephem_link["match_score"] > 0.5
    assert ephem_link["overlap_fraction"] > 0.5
    assert ephem_link["mean_mahalanobis"] < 5.0

    # Orbit Linking (self-linking should yield high match_score & near-zero Mahalanobis)
    orb_link = statorb.orbit_linking(cs_g, cs_u, dyn_model="2", ctx=ctx)
    assert orb_link["mahalanobis_distance"] < 2.0
    assert orb_link["kde_overlap"] > 0.5
    assert orb_link["match_score"] > 0.5

    # 2. Real K08K42V (2008 KV42) short-arc statistical ranging + LSL (guarded for standalone CI)
    if os.path.isfile(K08K42V_RANGING_PATH):
        obs_k08_rng = statorb.apply_veres2017_weights(statorb.parse_mpc80_file(K08K42V_RANGING_PATH)[0])
        ens_k08 = statorb.statistical_ranging(
            obs_k08_rng,
            method="automatic",
            n_samples=150,
            max_trials=40000,
            n_iterations=3,
            rho1_min=5.0,
            rho1_max=60.0,
            dchi2_max=30.0,
            dyn_model="2",
            seed=42,
            ctx=ctx,
        )
        assert ens_k08["states"].shape[0] > 20
        assert ens_k08["best_chi2"] < 20.0

    # LSL on full 15-obs 38-day K08K42V arc (requires OBSCODE.dat for stations 807 & 696)
    if (
        os.path.isfile(K08K42V_LSL_PATH)
        and ctx.has_observatory("807")
        and ctx.has_observatory("696")
    ):
        obs_k08_lsl = statorb.apply_veres2017_weights(statorb.parse_mpc80_file(K08K42V_LSL_PATH)[0])
        ens_init = statorb.statistical_ranging(
            obs_k08_lsl,
            method="automatic",
            n_samples=150,
            max_trials=60000,
            n_iterations=3,
            rho1_min=10.0,
            rho1_max=50.0,
            dchi2_max=50.0,
            dyn_model="2",
            seed=99,
            ctx=ctx,
        )
        best_i = int(np.argmin(ens_init["chi2"]))
        fit_k08 = statorb.differential_correction(
            ens_init["states"][best_i],
            ens_init["epoch_mjd_tt"],
            obs_k08_lsl,
            dyn_model="N",
            integrator="ias15",
            frame="ecliptic",
            outlier_rejection=True,
            max_iterations=50,
            ctx=ctx,
        )
        assert fit_k08["rms_arcsec"] < 2.0
        # 2008 KV42 is a famous retrograde TNO (i ~ 103.4 deg)
        kep_k08 = statorb.transform_elements(
            fit_k08["state"].reshape(1, 6), "cartesian", "keplerian", fit_k08["epoch_mjd_tt"]
        )[0]
        assert np.rad2deg(kep_k08[2]) > 90.0


def test_analysis_and_photometry() -> None:
    earth = np.array([1.0, 0.0167, 0.0, 0.0, np.deg2rad(102.9), 0.0])
    apollo = np.array([1.47, 0.56, np.deg2rad(6.35), np.deg2rad(35.7), np.deg2rad(285.9), 0.0])
    ceres = np.array([2.766, 0.079, np.deg2rad(10.59), np.deg2rad(80.3), np.deg2rad(73.6), 0.0])
    pluto = np.array([39.48, 0.249, np.deg2rad(17.16), np.deg2rad(110.3), np.deg2rad(113.8), 0.0])

    d_moid = statorb.moid(earth, apollo)
    assert 0.0 <= d_moid < 0.1
    assert abs(statorb.moid(earth, earth)) < 1e-10

    t_jup = statorb.tisserand_parameter(ceres)
    assert 3.2 < t_jup < 3.4

    assert statorb.classify_orbit(apollo) == "Apollo"
    assert statorb.classify_orbit(ceres) == "MainBelt"
    assert statorb.classify_orbit(pluto) == "TransNeptunian"

    # H-G & H-G1-G2 photometry + phase curve fitting
    v0 = statorb.apparent_magnitude_hg(15.0, 0.15, 1.0, 1.0, 0.0)
    assert abs(v0 - 15.0) < 1e-10

    v_hg1g2 = statorb.apparent_magnitude_hg1g2(15.0, 0.15, 0.65, 2.0, 1.5, np.deg2rad(10.0))
    assert np.isfinite(v_hg1g2) and v_hg1g2 > 15.0

    phases = np.deg2rad([0.5, 2.0, 5.0, 10.0, 18.0, 28.0])
    rs = np.full_like(phases, 2.2)
    ds = np.full_like(phases, 1.4)
    vmags = np.array([statorb.apparent_magnitude_hg(14.25, 0.22, r, d, p) for r, d, p in zip(rs, ds, phases)])
    h_fit, g_fit, rms = statorb.fit_hg_phase_curve(rs, ds, phases, vmags)
    assert abs(h_fit - 14.25) < 1e-6
    assert abs(g_fit - 0.22) < 1e-6
    assert rms < 1e-9

    h_fixed, g_fixed, rms_fixed = statorb.fit_hg_phase_curve(rs, ds, phases, vmags, fixed_g=0.22)
    assert abs(h_fixed - 14.25) < 1e-6
    assert abs(g_fixed - 0.22) < 1e-12
    assert rms_fixed < 1e-9


def test_cli_subcommands(tmp_path) -> None:
    def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "statorb.cli", *args],
            capture_output=True,
            text=True,
            check=True,
        )

    res_info = run_cli("info")
    assert f"statorb {statorb.__version__}" in res_info.stdout

    res_cite = run_cli("cite")
    assert "@article{granvik2009_openorb" in res_cite.stdout

    if os.path.isfile(K08K42V_RANGING_PATH):
        rng_mpc_path = K08K42V_RANGING_PATH
    else:
        fallback_mpc = tmp_path / "sample_ranging.mpc"
        fallback_mpc.write_text(_INLINE_MPC80_SAMPLE, encoding="utf-8")
        rng_mpc_path = str(fallback_mpc)

    out_psv = tmp_path / "k08.psv"
    run_cli("convert", rng_mpc_path, "--to", "psv", "-o", str(out_psv))
    assert out_psv.is_file()
    assert "2008 KV42" in out_psv.read_text(encoding="utf-8")

    res_rng = run_cli(
        "ranging",
        rng_mpc_path,
        "--n-samples",
        "40",
        "--max-trials",
        "20000",
        "--rho-min",
        "5.0",
        "--rho-max",
        "60.0",
    )
    rng_data = json.loads(res_rng.stdout)
    assert rng_data["n_samples"] > 0

    res_eph = run_cli(
        "ephemeris",
        "--elements",
        "2.5,0.1,0.1,1.0,2.0,0.5",
        "--element-type",
        "keplerian",
        "--orbit-epoch",
        "60000.0",
        "--start",
        "60000.0",
        "--end",
        "60002.0",
        "--step",
        "1.0",
        "--site",
        "568",
    )
    eph_rows = json.loads(res_eph.stdout)
    assert len(eph_rows) == 3
    assert "ra_deg" in eph_rows[0]

    # Test installed `statorb` console script + `lsl` subcommand on real K08K42V_lsl.mpc
    statorb_bin = os.path.join(os.path.dirname(sys.executable), "statorb")
    if os.path.isfile(statorb_bin) and os.path.isfile(OBSCODE_PATH) and os.path.isfile(K08K42V_LSL_PATH):
        res_lsl = subprocess.run(
            [
                statorb_bin,
                "--obscode",
                OBSCODE_PATH,
                "lsl",
                K08K42V_LSL_PATH,
                "--veres2017",
                "--dyn-model",
                "2",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        lsl_data = json.loads(res_lsl.stdout)
        assert lsl_data["rms_arcsec"] < 2.0


def test_ranging_methods_and_error_handling(ctx: statorb.EphemerisContext) -> None:
    if os.path.isfile(K08K42V_RANGING_PATH):
        obs_rng = statorb.apply_veres2017_weights(statorb.parse_mpc80_file(K08K42V_RANGING_PATH)[0])
    else:
        obs_rng = statorb.apply_veres2017_weights(statorb.parse_mpc80(_INLINE_MPC80_SAMPLE)[0])
    for method in ("mc", "stepwise", "random_walk"):
        ens = statorb.statistical_ranging(
            obs_rng,
            method=method,
            n_samples=40,
            max_trials=20000,
            n_iterations=2,
            rho1_min=5.0,
            rho1_max=60.0,
            dchi2_max=30.0,
            use_jeffreys_prior=(method == "mc"),
            dyn_model="2",
            seed=11,
            ctx=ctx,
        )
        assert ens["states"].shape[0] > 0
        assert np.isclose(np.sum(ens["weights"]), 1.0, atol=1e-6)

    # Error handling checks
    with pytest.raises(ValueError):
        statorb.convert_epoch(60000.0, "INVALID", "TT")
    with pytest.raises(ValueError):
        statorb.transform_elements(np.zeros((1, 5)), "keplerian", "cartesian", 60000.0)
    with pytest.raises(ValueError):
        ctx.body_state("PlanetNine", 60000.0)


def test_virtual_observation_mcmc_and_observation_sampling(ctx: statorb.EphemerisContext) -> None:
    epoch0 = 60000.0
    kep_true = np.array(
        [[2.55, 0.12, np.deg2rad(7.0), np.deg2rad(95.0), np.deg2rad(120.0), np.deg2rad(35.0)]],
        dtype=np.float64,
    )
    state_ecl_true = statorb.transform_elements(
        kep_true, "keplerian", "cartesian", epoch0, frame="ecliptic"
    )[0]

    # Short-arc synthetic observations (5 epochs over 6 days)
    obs_epochs = np.linspace(epoch0, epoch0 + 6.0, 5)
    obs = _make_synthetic_obs(
        state_ecl_true,
        epoch0,
        obs_epochs,
        "568",
        ctx,
        dyn_model="2",
        sigma_arcsec=0.3,
        noise_seed=None,
        designation="2026 VOMCMC",
    )
    eph_true = statorb.ephemeris_batch(
        state_ecl_true.reshape(1, 6),
        epoch0,
        18.0,
        0.15,
        obs_epochs,
        "568",
        dyn_model="2",
        frame="ecliptic",
        ctx=ctx,
    )
    rho1_true = float(eph_true["delta_au"][0, 0])
    rho2_true = float(eph_true["delta_au"][0, -1])

    expected_keys = {
        "states",
        "keplerian",
        "chi2",
        "weights",
        "rho1_au",
        "rho2_au",
        "epoch_mjd_tt",
        "best_chi2",
        "n_trials",
        "acceptance_rate",
    }

    # 1. Virtual Observation MCMC (explicit target epoch + near-truth init ranges)
    vomcmc = statorb.virtual_observation_mcmc(
        obs,
        target_epoch_mjd_tt=epoch0,
        n_samples=150,
        burn_in=80,
        thin=2,
        rho1_init=rho1_true,
        rho2_init=rho2_true,
        dyn_model="2",
        seed=42,
        ctx=ctx,
    )
    assert expected_keys.issubset(vomcmc.keys())
    assert vomcmc["states"].shape == (150, 6)
    assert vomcmc["keplerian"].shape == (150, 6)
    assert np.all(np.isfinite(vomcmc["states"]))
    assert np.isclose(np.sum(vomcmc["weights"]), 1.0, atol=1e-10)
    assert abs(vomcmc["epoch_mjd_tt"] - epoch0) < 1e-12
    assert vomcmc["best_chi2"] < 5.0
    assert vomcmc["n_trials"] == 80 + 150 * 2
    assert 0.05 < vomcmc["acceptance_rate"] < 0.95

    # Also verify default target_epoch_mjd_tt=None uses arc midpoint
    vomcmc_mid = statorb.virtual_observation_mcmc(
        obs,
        n_samples=40,
        burn_in=20,
        thin=1,
        rho1_init=rho1_true,
        rho2_init=rho2_true,
        dyn_model="2",
        seed=43,
        ctx=ctx,
    )
    assert abs(vomcmc_mid["epoch_mjd_tt"] - (epoch0 + 3.0)) < 1e-12
    assert vomcmc_mid["states"].shape == (40, 6)

    # 2. Observation Sampling (Independence MH & Random-Walk MH)
    for mode in ("independence", "random_walk"):
        os_ens = statorb.observation_sampling(
            obs,
            target_epoch_mjd_tt=epoch0,
            mode=mode,
            n_samples=120,
            burn_in=50,
            rho1_init=rho1_true,
            rho2_init=rho2_true,
            dyn_model="2",
            seed=99,
            ctx=ctx,
        )
        assert expected_keys.issubset(os_ens.keys())
        assert os_ens["states"].shape == (120, 6)
        assert os_ens["keplerian"].shape == (120, 6)
        assert np.all(np.isfinite(os_ens["states"]))
        assert np.isclose(np.sum(os_ens["weights"]), 1.0, atol=1e-10)
        assert os_ens["best_chi2"] < 5.0
        assert os_ens["acceptance_rate"] > 0.05

    with pytest.raises(ValueError):
        statorb.observation_sampling(obs, mode="invalid_mode", n_samples=10, burn_in=5, ctx=ctx)
    with pytest.raises(ValueError):
        statorb.virtual_observation_mcmc(obs, rho1_init=-1.0, n_samples=10, burn_in=5, ctx=ctx)


def _simulate_close_encounter_obs(
    r_t0: np.ndarray,
    v_t0: np.ndarray,
    r_p0: np.ndarray,
    v_p0: np.ndarray,
    mass_1e11: float,
    epoch0: float,
    obs_days: np.ndarray,
    ctx: statorb.EphemerisContext,
    sigma_arcsec: float = 0.05,
) -> dict:
    """Generate deflected test-asteroid astrometry matching CloseEncounterLikelihood physics."""
    gm_sun = 0.01720209895**2
    inv_c = 149597870.7 / (299792.458 * 86400.0)
    gm_p = mass_1e11 * 1e-11 * gm_sun
    eps2 = 1e-12
    obl = np.deg2rad(84381.448 / 3600.0)
    c_obl, s_obl = np.cos(obl), np.sin(obl)

    def ecl_to_eq(v: np.ndarray) -> np.ndarray:
        return np.array([v[0], c_obl * v[1] - s_obl * v[2], s_obl * v[1] + c_obl * v[2]])

    def accel_test(rt: np.ndarray, rp: np.ndarray) -> np.ndarray:
        r2 = float(np.dot(rt, rt))
        acc = rt * (-gm_sun / max(r2 * np.sqrt(r2), 1e-30))
        if gm_p != 0.0:
            dr = rp - rt
            d2 = float(np.dot(dr, dr)) + eps2
            rp2 = float(np.dot(rp, rp))
            acc = acc + dr * (gm_p / (d2 * np.sqrt(d2))) - rp * (gm_p / max(rp2 * np.sqrt(rp2), 1e-30))
        return acc

    def accel_pert(rp: np.ndarray) -> np.ndarray:
        rp2 = float(np.dot(rp, rp))
        return rp * (-(gm_sun + gm_p) / max(rp2 * np.sqrt(rp2), 1e-30))

    def integrate(t_cur: float, t_target: float, rt: np.ndarray, vt: np.ndarray, rp: np.ndarray, vp: np.ndarray):
        rem = t_target - t_cur
        while abs(rem) > 1e-12:
            d = float(np.linalg.norm(rp - rt))
            step = min(max(d * 2.5, 0.01), 1.0)
            h = np.sign(rem) * min(abs(rem), step)
            k1_rt, k1_vt, k1_rp, k1_vp = vt, accel_test(rt, rp), vp, accel_pert(rp)
            rt2, vt2 = rt + 0.5 * h * k1_rt, vt + 0.5 * h * k1_vt
            rp2, vp2 = rp + 0.5 * h * k1_rp, vp + 0.5 * h * k1_vp
            k2_rt, k2_vt, k2_rp, k2_vp = vt2, accel_test(rt2, rp2), vp2, accel_pert(rp2)
            rt3, vt3 = rt + 0.5 * h * k2_rt, vt + 0.5 * h * k2_vt
            rp3, vp3 = rp + 0.5 * h * k2_rp, vp + 0.5 * h * k2_vp
            k3_rt, k3_vt, k3_rp, k3_vp = vt3, accel_test(rt3, rp3), vp3, accel_pert(rp3)
            rt4, vt4 = rt + h * k3_rt, vt + h * k3_vt
            rp4, vp4 = rp + h * k3_rp, vp + h * k3_vp
            k4_rt, k4_vt, k4_rp, k4_vp = vt4, accel_test(rt4, rp4), vp4, accel_pert(rp4)
            s = h / 6.0
            rt = rt + s * (k1_rt + 2.0 * k2_rt + 2.0 * k3_rt + k4_rt)
            vt = vt + s * (k1_vt + 2.0 * k2_vt + 2.0 * k3_vt + k4_vt)
            rp = rp + s * (k1_rp + 2.0 * k2_rp + 2.0 * k3_rp + k4_rp)
            vp = vp + s * (k1_vp + 2.0 * k2_vp + 2.0 * k3_vp + k4_vp)
            t_cur += h
            rem = t_target - t_cur
        return rt, vt, rp, vp

    ras = np.zeros(len(obs_days), dtype=np.float64)
    decs = np.zeros(len(obs_days), dtype=np.float64)
    epochs = epoch0 + obs_days

    for idx, dt in enumerate(obs_days):
        rt, vt, rp, _ = integrate(0.0, float(dt), r_t0.copy(), v_t0.copy(), r_p0.copy(), v_p0.copy())
        obs_eq = ctx.observer_state("500", float(epochs[idx]), timescale="TT", frame="equatorial")[:3]
        r_eq = ecl_to_eq(rt)
        v_eq = ecl_to_eq(vt)
        a_eq = ecl_to_eq(accel_test(rt, rp))
        lt = float(np.linalg.norm(r_eq - obs_eq)) * inv_c
        rho_vec = r_eq - v_eq * lt + 0.5 * lt * lt * a_eq - obs_eq
        lt = float(np.linalg.norm(rho_vec)) * inv_c
        rho_vec = r_eq - v_eq * lt + 0.5 * lt * lt * a_eq - obs_eq
        rho = max(float(np.linalg.norm(rho_vec)), 1e-12)
        ras[idx] = float(np.arctan2(rho_vec[1], rho_vec[0]) % (2.0 * np.pi))
        decs[idx] = float(np.arcsin(np.clip(rho_vec[2] / rho, -1.0, 1.0)))

    sig_rad = np.deg2rad(sigma_arcsec / 3600.0)
    m = len(obs_days)
    return {
        "designation": "TEST-DEFLECT",
        "epoch_mjd_tt": epochs,
        "ra_rad": ras,
        "dec_rad": decs,
        "sigma_ra_rad": np.full(m, sig_rad, dtype=np.float64),
        "sigma_dec_rad": np.full(m, sig_rad, dtype=np.float64),
        "corr_ra_dec": np.zeros(m, dtype=np.float64),
        "obs_code": ["500"] * m,
        "active": np.ones(m, dtype=bool),
    }


def test_mass_estimation_mcmc_gaswam_and_ram(ctx: statorb.EphemerisContext) -> None:
    epoch0 = 60000.0
    gm_sun = 0.01720209895**2

    # Perturber on circular ecliptic orbit at r = 2.5 AU (Ceres-scale mass = 50e-11 M_sun)
    r_p0 = np.array([2.5, 0.0, 0.0], dtype=np.float64)
    v_p0 = np.array([0.0, np.sqrt(gm_sun / 2.5), 0.0], dtype=np.float64)

    # Test asteroid undergoing a ~0.003 AU close encounter near epoch0
    r_t0 = np.array([2.5025, -0.0012, 0.0008], dtype=np.float64)
    v_t0 = np.array([-0.0007, np.sqrt(gm_sun / 2.5) * 0.985, 0.0003], dtype=np.float64)

    true_mass_1e11 = 50.0
    obs_days = np.array([-40.0, -30.0, -20.0, -10.0, 15.0, 35.0, 60.0, 85.0, 110.0])

    obs_true = _simulate_close_encounter_obs(
        r_t0, v_t0, r_p0, v_p0, true_mass_1e11, epoch0, obs_days, ctx, sigma_arcsec=0.05
    )
    obs_zero = _simulate_close_encounter_obs(
        r_t0, v_t0, r_p0, v_p0, 0.0, epoch0, obs_days, ctx, sigma_arcsec=0.05
    )

    # Confirm close encounter produces a clearly measurable deflection (> 0.5 arcsec)
    dra = ((obs_true["ra_rad"][-1] - obs_zero["ra_rad"][-1] + np.pi) % (2.0 * np.pi) - np.pi) * np.cos(
        obs_true["dec_rad"][-1]
    )
    ddec = obs_true["dec_rad"][-1] - obs_zero["dec_rad"][-1]
    deflection_arcsec = float(np.rad2deg(np.hypot(dra, ddec)) * 3600.0)
    assert deflection_arcsec > 0.5

    test_states = np.concatenate([r_t0, v_t0]).reshape(1, 6)
    pert_states = np.concatenate([r_p0, v_p0]).reshape(1, 6)

    for flavor in ("gaswam", "ram"):
        res = statorb.mass_estimation_mcmc(
            test_states,
            pert_states,
            [42.0],
            epoch0,
            [obs_true],
            flavor=flavor,
            n_samples=800,
            burn_in=400,
            thin=1,
            n_chains=2,
            lock_masses=False,
            mass_unit="solar_masses_1e11",
            seed=2026,
            ctx=ctx,
        )
        assert res["masses_median"].shape == (1,)
        assert res["masses_mean"].shape == (1,)
        assert res["masses_std"].shape == (1,)
        assert res["masses_ci68"].shape == (1, 2)
        assert res["masses_ci95"].shape == (1, 2)
        assert res["r_hat"].shape == (7,)
        assert res["ess"].shape == (7,)
        assert res["acceptance_rates"].shape == (2,)
        assert res["samples"].shape == (1600, 7)
        assert res["log_posteriors"].shape == (1600,)

        ci95_lo, ci95_hi = res["masses_ci95"][0]
        ci68_lo, ci68_hi = res["masses_ci68"][0]
        med = float(res["masses_median"][0])
        mean = float(res["masses_mean"][0])
        std = float(res["masses_std"][0])
        assert ci95_lo <= ci68_lo <= med <= ci68_hi <= ci95_hi
        assert np.all(np.isfinite(res["r_hat"]))
        assert np.all(res["ess"] > 1.0)
        assert np.all((res["acceptance_rates"] > 0.05) & (res["acceptance_rates"] < 0.85))
        assert abs(mean - true_mass_1e11) < 5.0 * max(std, 1.5), (
            f"{flavor}: recovered mass {mean:.2f} +/- {std:.2f} vs truth {true_mass_1e11}"
        )

    # Verify lock_masses=True holds perturber mass fixed
    res_locked = statorb.mass_estimation_mcmc(
        test_states,
        pert_states,
        [42.0],
        epoch0,
        [obs_true],
        flavor="gaswam",
        n_samples=150,
        burn_in=50,
        thin=1,
        n_chains=2,
        lock_masses=True,
        mass_unit="solar_masses_1e11",
        seed=7,
        ctx=ctx,
    )
    assert np.all(res_locked["samples"][:, 6] == 42.0)
    assert res_locked["masses_std"][0] < 1e-12


@pytest.mark.skipif(not os.path.exists(DE440S_PATH), reason="DE440s SPK kernel not present")
def test_de440s_spk_ephemeris_live() -> None:
    obscode = OBSCODE_PATH if os.path.isfile(OBSCODE_PATH) else None
    spk_ctx = statorb.EphemerisContext.from_spk(DE440S_PATH, obscode_path=obscode)
    ana_ctx = statorb.EphemerisContext.analytical(obscode_path=obscode)
    assert spk_ctx.is_spk

    # Check J2000.0 (2000-01-01 12:00:00 TDB, MJD 51544.5) and modern epoch (MJD 60000.0 TT)
    j2000_mjd = 51544.5
    earth_j2000 = spk_ctx.body_state("Earth", j2000_mjd, timescale="TDB", frame="equatorial")
    mars_j2000 = spk_ctx.body_state("Mars", j2000_mjd, timescale="TDB", frame="equatorial")
    jupiter_j2000 = spk_ctx.body_state("Jupiter", j2000_mjd, timescale="TDB", frame="equatorial")
    moon_j2000 = spk_ctx.body_state("Moon", j2000_mjd, timescale="TDB", frame="equatorial")

    for st in (earth_j2000, mars_j2000, jupiter_j2000, moon_j2000):
        assert st.shape == (6,)
        assert np.all(np.isfinite(st))

    # Earth at J2000.0 (near perihelion, Jan 1.5 2000): r ~ 0.98332 AU, v ~ 0.01749 AU/day
    r_earth = float(np.linalg.norm(earth_j2000[:3]))
    v_earth = float(np.linalg.norm(earth_j2000[3:6]))
    assert abs(r_earth - 0.98332) < 2e-4
    assert abs(v_earth - 0.01749) < 2e-4

    # JPL DE440 reference heliocentric ICRF position of Earth at J2000.0 (AU):
    # (-0.177135, +0.887250, +0.384692) within ~1e-3 AU
    np.testing.assert_allclose(earth_j2000[:3], [-0.177135, 0.887250, 0.384692], atol=1e-3)

    # Mars at J2000.0: r ~ 1.391 AU
    r_mars = float(np.linalg.norm(mars_j2000[:3]))
    assert 1.38 < r_mars < 1.67

    # Jupiter at J2000.0: r ~ 4.966 AU
    r_jup = float(np.linalg.norm(jupiter_j2000[:3]))
    assert 4.95 < r_jup < 5.46

    # Moon relative to Earth at J2000.0: geocentric distance ~ 402,492 km (~0.0026905 AU), speed ~ 0.00056 AU/day
    moon_geo = moon_j2000 - earth_j2000
    r_moon_geo_au = float(np.linalg.norm(moon_geo[:3]))
    v_moon_geo_aud = float(np.linalg.norm(moon_geo[3:6]))
    assert 0.00235 < r_moon_geo_au < 0.00275
    assert 0.00050 < v_moon_geo_aud < 0.00065

    # Cross-check DE440s vs analytical ephemeris at MJD 60000.0 TT in Ecliptic frame
    for body, tol_au in (("Earth", 5e-3), ("Mars", 1e-2), ("Jupiter", 5e-2)):
        st_spk = spk_ctx.body_state(body, 60000.0, timescale="TT", frame="ecliptic")
        st_ana = ana_ctx.body_state(body, 60000.0, timescale="TT", frame="ecliptic")
        assert np.linalg.norm(st_spk[:3] - st_ana[:3]) < tol_au

    # Verify N-body IAS15 propagation works seamlessly with the live DE440s SPK context
    kep = np.array([[2.4, 0.14, np.deg2rad(6.0), np.deg2rad(85.0), np.deg2rad(130.0), np.deg2rad(40.0)]])
    c0 = statorb.transform_elements(kep, "keplerian", "cartesian", 60000.0)
    c1, _ = statorb.propagate_batch(c0, 60000.0, 60030.0, dyn_model="N", integrator="ias15", ctx=spk_ctx)
    c0_back, _ = statorb.propagate_batch(c1, 60030.0, 60000.0, dyn_model="N", integrator="ias15", ctx=spk_ctx)
    np.testing.assert_allclose(c0_back, c0, atol=1e-11)




def test_observation_set_dataclass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    obs_list = statorb.ObservationSet.from_mpc80(_INLINE_MPC80_SAMPLE)
    assert len(obs_list) == 1
    obs = obs_list[0]
    assert isinstance(obs, statorb.ObservationSet)
    assert obs.designation == "2008 KV42"
    assert len(obs) == 3
    assert obs.n_active == 3
    assert obs.arc_days == pytest.approx(obs.epoch_mjd_tt[-1] - obs.epoch_mjd_tt[0], abs=1e-12)
    assert obs.arc_days > 0.05

    # from_mpc80_file round-trip
    mpc_file = tmp_path / "sample.mpc"
    mpc_file.write_text(obs.to_mpc80(), encoding="utf-8")
    from_file = statorb.ObservationSet.from_mpc80_file(mpc_file)
    assert len(from_file) == 1
    np.testing.assert_allclose(from_file[0].ra_rad, obs.ra_rad, atol=1e-6)
    np.testing.assert_allclose(from_file[0].dec_rad, obs.dec_rad, atol=1e-6)

    # ADES PSV & XML round-trips
    psv_text = obs.to_ades_psv()
    assert "2008 KV42" in psv_text
    re_psv = statorb.ObservationSet.from_ades_psv(psv_text)[0]
    np.testing.assert_allclose(re_psv.ra_rad, obs.ra_rad, atol=1e-7)

    xml_text = obs.to_ades_xml()
    re_xml = statorb.ObservationSet.from_ades_xml(xml_text)[0]
    np.testing.assert_allclose(re_xml.dec_rad, obs.dec_rad, atol=1e-7)

    # Gaia CSV constructor
    gaia_csv = (
        "number_mp,denomination,epoch_utc,ra,dec,ra_error_random,dec_error_random,"
        "ra_dec_corr_random,ra_error_systematic,dec_error_systematic,ra_dec_corr_systematic,"
        "g_mag,x_gaia,y_gaia,z_gaia\n"
        "1,ceres,2450.5,123.456789,-12.345678,3.0,4.0,0.5,4.0,3.0,-0.25,7.45,0.51,-0.78,-0.34\n"
    )
    gaia_obs = statorb.ObservationSet.from_gaia_csv(gaia_csv)[0]
    assert gaia_obs.designation == "1"
    assert gaia_obs.n_active == 1
    assert gaia_obs.arc_days == 0.0

    # to_dict / from_dict & Veres (2017) weighting
    weighted = obs.apply_veres2017_weights()
    assert isinstance(weighted, statorb.ObservationSet)
    assert np.all(weighted.sigma_ra_rad > 0.0)
    d = weighted.to_dict()
    re_dict = statorb.ObservationSet.from_dict(d)
    np.testing.assert_allclose(re_dict.sigma_ra_rad, weighted.sigma_ra_rad)
    assert re_dict.obs_code == weighted.obs_code

    # Deactivating last observation reduces n_active and arc_days
    re_dict.active[-1] = False
    assert re_dict.n_active == 2
    assert re_dict.arc_days < obs.arc_days

    # Optional astropy export: verify clean ImportError when astropy is unavailable
    monkeypatch.setitem(sys.modules, "astropy", None)
    monkeypatch.setitem(sys.modules, "astropy.table", None)
    with pytest.raises(ImportError, match="astropy"):
        obs.to_astropy_table()


def test_orbit_ensemble_and_fit_result_dataclasses(ctx: statorb.EphemerisContext) -> None:
    epoch0 = 60000.0
    kep_true = np.array(
        [[2.4, 0.14, np.deg2rad(6.0), np.deg2rad(85.0), np.deg2rad(130.0), np.deg2rad(40.0)]]
    )
    state_ecl_true = statorb.transform_elements(
        kep_true, "keplerian", "cartesian", epoch0, frame="ecliptic"
    )[0]
    state_eq_true = statorb.transform_elements(
        kep_true, "keplerian", "cartesian", epoch0, frame="equatorial"
    )[0]

    obs_epochs = np.linspace(epoch0, epoch0 + 18.0, 8)
    obs = statorb.ObservationSet.from_dict(
        _make_synthetic_obs(
            state_ecl_true, epoch0, obs_epochs, "568", ctx, dyn_model="2", sigma_arcsec=0.1, noise_seed=77
        )
    )

    # OrbitEnsemble from statistical_ranging
    ens_dict = statorb.statistical_ranging(
        obs.to_dict(),
        target_epoch_mjd_tt=epoch0,
        method="automatic",
        n_samples=120,
        max_trials=30000,
        n_iterations=3,
        rho1_min=0.5,
        rho1_max=5.0,
        dchi2_max=30.0,
        dyn_model="2",
        seed=42,
        ctx=ctx,
    )
    ens = statorb.OrbitEnsemble.from_dict(ens_dict)
    assert isinstance(ens, statorb.OrbitEnsemble)
    assert len(ens) == ens_dict["states"].shape[0]
    assert ens.frame == "ecliptic"

    # Weighted quantiles & credible intervals
    a_lo, a_hi = ens.credible_interval("a", level=0.95)
    a_med = ens.weighted_quantile(ens.keplerian[:, 0], 0.5)
    assert a_lo <= a_med <= a_hi
    q_arr = ens.weighted_quantile(ens.keplerian[:, 1], [0.16, 0.5, 0.84])
    assert isinstance(q_arr, np.ndarray) and q_arr.shape == (3,)
    assert q_arr[0] <= q_arr[1] <= q_arr[2]

    for elem in ("e", "i_deg", "q", "x", "rho1_au"):
        lo, hi = ens.credible_interval(elem, level=0.68)
        assert np.isfinite(lo) and np.isfinite(hi) and lo <= hi

    with pytest.raises(ValueError):
        ens.credible_interval("unknown_elem")
    with pytest.raises(ValueError):
        ens.credible_interval("a", level=1.5)

    # best_orbit(), to_dict() round-trip, and summary()
    best = ens.best_orbit()
    assert best["state"].shape == (6,)
    assert best["keplerian"].shape == (6,)
    assert best["chi2"] == pytest.approx(float(np.min(ens.chi2)))

    roundtrip_link = statorb.orbit_linking(ens.to_dict(), ens.to_dict(), dyn_model="2", ctx=ctx)
    assert roundtrip_link["match_score"] > 0.5

    ens_summary = ens.summary()
    assert "OrbitEnsemble(" in ens_summary
    assert "95% CI" in ens_summary

    # FitResult from differential_correction
    init_eq = state_eq_true + np.array([1e-3, -1e-3, 5e-4, 1e-5, -1e-5, 5e-6])
    fit_dict = statorb.differential_correction(
        init_eq,
        epoch0,
        obs.to_dict(),
        dyn_model="2",
        frame="equatorial",
        max_iterations=40,
        ctx=ctx,
    )
    fit = statorb.FitResult.from_dict(fit_dict)
    assert isinstance(fit, statorb.FitResult)
    assert fit.converged
    assert fit.sigma_pos_km() > 0.0 and np.isfinite(fit.sigma_pos_km())

    # Exact sigma_pos_km check on known diagonal covariance: sqrt(3 * (1e-6)^2) * AU_KM
    fit_diag = statorb.FitResult.from_dict(
        {
            **fit.to_dict(),
            "covariance": np.diag([1e-12, 1e-12, 1e-12, 1e-16, 1e-16, 1e-16]),
        }
    )
    assert fit_diag.sigma_pos_km() == pytest.approx(np.sqrt(3.0) * 1e-6 * 149_597_870.7, rel=1e-12)

    fit_back = fit.to_dict()
    np.testing.assert_allclose(fit_back["state"], fit.state)
    np.testing.assert_allclose(fit_back["covariance"], fit.covariance)

    fit_summary = fit.summary()
    assert "FitResult(" in fit_summary
    assert "sigma_pos=" in fit_summary


def test_mass_estimation_result_dataclass() -> None:
    raw = {
        "masses_median": np.array([50.2]),
        "masses_mean": np.array([50.4]),
        "masses_std": np.array([1.8]),
        "masses_ci68": np.array([[48.5, 52.1]]),
        "masses_ci95": np.array([[46.8, 54.0]]),
        "r_hat": np.array([1.01, 1.00, 1.02, 1.01, 1.00, 1.01, 1.005]),
        "ess": np.array([320.0, 310.0, 290.0, 305.0, 315.0, 300.0, 280.0]),
        "acceptance_rates": np.array([0.24, 0.26]),
        "samples": np.zeros((200, 7), dtype=np.float64),
        "log_posteriors": np.full(200, -12.5, dtype=np.float64),
        "max_r_hat": 1.02,
        "min_ess": 280.0,
    }
    res = statorb.MassEstimationResult.from_dict(raw)
    assert isinstance(res, statorb.MassEstimationResult)
    assert res.max_r_hat == pytest.approx(1.02)
    assert res.min_ess == pytest.approx(280.0)

    d = res.to_dict()
    np.testing.assert_allclose(d["masses_median"], raw["masses_median"])
    np.testing.assert_allclose(d["masses_ci95"], raw["masses_ci95"])
    assert d["max_r_hat"] == pytest.approx(1.02)

    summary = res.summary()
    assert "MassEstimationResult(" in summary
    assert "perturber[0]" in summary
    assert "95% CI" in summary

    # Single-chain case where max_r_hat is None
    raw_single = {**raw, "max_r_hat": None, "r_hat": np.full(7, np.nan)}
    res_single = statorb.MassEstimationResult.from_dict(raw_single)
    assert res_single.max_r_hat is None
    assert "max_r_hat=n/a" in res_single.summary()


def _write_synthetic_type2_spk(path: Path, bodies: list[tuple[int, tuple[float, float, float]]]) -> Path:
    """Write a minimal valid little-endian DAF/SPK Type 2 kernel with constant-position bodies (AU)."""
    import struct

    record_bytes = 1024
    au_km = 149_597_870.7
    day_sec = 86_400.0
    # Cover J2000 +/- 40000 days (~1900-2100) so MJD 60000 TT is inside coverage.
    radius = 40_000.0 * day_sec
    init = -radius
    intlen = 2.0 * radius
    rsize = 8

    data = bytearray()
    summaries = []
    addr = 3 * 128 + 1
    for target, (x_au, y_au, z_au) in bodies:
        start = addr
        rec = (0.0, radius, x_au * au_km, 0.0, y_au * au_km, 0.0, z_au * au_km, 0.0)
        data.extend(struct.pack("<8d", *rec))
        data.extend(struct.pack("<4d", init, intlen, float(rsize), 1.0))
        addr += rsize + 4
        summaries.append((init, init + intlen, (target, 0, 1, 2, start, addr - 1)))

    buf = bytearray()
    buf.extend(b"DAF/SPK ")
    buf.extend(struct.pack("<2i", 2, 6))
    buf.extend(b" " * 60)
    buf.extend(struct.pack("<3i", 2, 2, addr))
    buf.extend(b"LTL-IEEE")
    buf.extend(b"\x00" * (record_bytes - len(buf)))

    buf.extend(struct.pack("<3d", 0.0, 0.0, float(len(summaries))))
    for a, b, ints in summaries:
        buf.extend(struct.pack("<2d6i", a, b, *ints))
    buf.extend(b"\x00" * (2 * record_bytes - len(buf)))
    buf.extend(b" " * record_bytes)
    buf.extend(data)

    path.write_bytes(bytes(buf))
    return path


def test_multi_spk_and_asteroid_perturbers(tmp_path: Path) -> None:
    ana = statorb.EphemerisContext.analytical()
    assert ana.asteroid_perturber_count == 0

    sun_spk = _write_synthetic_type2_spk(tmp_path / "sun.bsp", [(10, (0.0, 0.0, 0.0))])
    ast_spk = _write_synthetic_type2_spk(
        tmp_path / "asteroids.bsp",
        [(2_000_001, (2.75, 0.0, 0.0)), (2_000_004, (-2.36, 0.1, 0.05))],
    )

    # Multi-SPK list & tuple with include_asteroids=True/False
    ctx_list = statorb.EphemerisContext.from_spk([str(sun_spk), str(ast_spk)], include_asteroids=True)
    assert ctx_list.is_spk
    assert ctx_list.asteroid_perturber_count == 2

    ctx_tuple_no_ast = statorb.EphemerisContext.from_spk(
        (sun_spk, ast_spk), include_asteroids=False
    )
    assert ctx_tuple_no_ast.is_spk
    assert ctx_tuple_no_ast.asteroid_perturber_count == 0

    with pytest.raises(ValueError):
        statorb.EphemerisContext.from_spk([])

    if os.path.exists(DE440S_PATH):
        ctx_de = statorb.EphemerisContext.from_spk([DE440S_PATH], include_asteroids=True)
        assert ctx_de.is_spk
        assert ctx_de.asteroid_perturber_count == 0

        ctx_de_ast = statorb.EphemerisContext.from_spk(
            [DE440S_PATH, str(ast_spk)], include_asteroids=True
        )
        assert ctx_de_ast.asteroid_perturber_count == 2

        # Propagate a particle passing 0.01 AU from synthetic Ceres at (2.75, 0, 0) eq.
        st0 = np.array([[2.75, 0.01, 0.0, 0.0, 0.01037, 0.0]], dtype=np.float64)
        c_with, _ = statorb.propagate_batch(
            st0, 60000.0, 60005.0, dyn_model="N", integrator="bulirsch-stoer", frame="equatorial", ctx=ctx_de_ast
        )
        c_without, _ = statorb.propagate_batch(
            st0, 60000.0, 60005.0, dyn_model="N", integrator="bulirsch-stoer", frame="equatorial", ctx=ctx_de
        )
        deflection_km = float(np.linalg.norm(c_with[0, :3] - c_without[0, :3])) * 149_597_870.7
        assert deflection_km > 0.1
