//! End-to-end integration tests over the full statorb stack (no mocks):
//! statorb-io parsers/writers -> statorb-ephem observers/ephemerides -> statorb-dynamics
//! propagators (UniversalTwoBody, IAS15, Bulirsch-Stoer) -> statorb-inversion
//! (ranging, least squares, VoV, linking).

use std::path::{Path, PathBuf};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use statorb_core::elements::{
    cartesian_to_cometary, cartesian_to_keplerian, cometary_to_cartesian, keplerian_to_cartesian,
};
use statorb_core::{
    CartesianElements, CometaryElements, Epoch, Frame, KeplerianElements, Mat6, TimeScale, Vec3,
    Vec6, ARCSEC_TO_RAD, DEG_TO_RAD, GM_SUN, RAD_TO_DEG,
};
use statorb_dynamics::{
    BulirschStoer, ForceConfig, GaussRadau15, NBodyForceModel, Propagator, TwoBodyForceModel,
    UniversalTwoBody,
};
use statorb_ephem::{
    compute_ephemeris_barycentric, observer_heliocentric_state, project_covariance_to_sky,
    AnalyticalEphemeris, Body, ObservatoryCatalog, ObserverState, PlanetaryEphemeris,
};
use statorb_inversion::linking::{ephemeris_link_pair, ephemeris_linking, EphemerisLinkingConfig};
use statorb_inversion::lsq::{
    differential_correction, predict_sky, predict_sky_with_range, LeastSquaresConfig,
};
use statorb_inversion::ranging::{statistical_ranging, RangingConfig, RangingMethod};
use statorb_inversion::variation::{
    simplex_optimize, volume_of_variation, SimplexConfig, VovConfig, VovMode,
};
use statorb_inversion::OrbitEnsemble;
use statorb_io::{
    parse_ades_psv, parse_gaia_csv, parse_mpc80_file, write_ades_psv, Observation, ObservationSet,
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Resolve a test fixture file relative to the workspace root.
fn fixture_path(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(rel)
}

fn obscode_catalog() -> ObservatoryCatalog {
    ObservatoryCatalog::builtin()
}

fn ground_observers(
    set: &ObservationSet,
    cat: &ObservatoryCatalog,
    ephem: &AnalyticalEphemeris,
) -> Vec<ObserverState> {
    set.observations
        .iter()
        .map(|o| {
            let site = cat.get(&o.obs_code).expect("observatory code");
            observer_heliocentric_state(site, o.epoch, ephem, Frame::Equatorial)
                .expect("observer state")
        })
        .collect()
}

fn std_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1: f64 = rng.random::<f64>().max(1e-300);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn wrap_two_pi(x: f64) -> f64 {
    x.rem_euclid(2.0 * std::f64::consts::PI)
}

#[allow(clippy::too_many_arguments)]
fn make_obs(
    desig: &str,
    epoch: Epoch,
    ra: f64,
    dec: f64,
    sigma_rad: f64,
    code: &str,
) -> Observation {
    Observation {
        designation: desig.into(),
        epoch,
        ra_rad: ra,
        dec_rad: dec,
        sigma_ra_rad: sigma_rad,
        sigma_dec_rad: sigma_rad,
        corr_ra_dec: 0.0,
        mag: Some(20.5),
        mag_band: Some("w".into()),
        mag_sigma: Some(0.05),
        obs_code: code.into(),
        catalog_code: Some("Gaia3".into()),
        observer_offset_au: None,
        observer_offset_is_heliocentric: false,
        active: true,
    }
}

/// Keplerian elements with the true longitude placed at ecliptic longitude `lon` (opposition).
fn kepler_at_longitude(
    a: f64,
    e: f64,
    i: f64,
    node: f64,
    peri: f64,
    lon: f64,
) -> KeplerianElements {
    let nu = wrap_two_pi(lon - node - peri);
    let ecc_anom = 2.0 * (((1.0 - e) / (1.0 + e)).sqrt() * (nu / 2.0).tan()).atan();
    let mean_anom = wrap_two_pi(ecc_anom - e * ecc_anom.sin());
    KeplerianElements {
        a,
        e,
        i,
        omega_node: node,
        arg_peri: peri,
        mean_anom,
    }
}

fn ecliptic_longitude(v: Vec3) -> f64 {
    let ecl = Frame::rotate_vec3(v, Frame::Equatorial, Frame::Ecliptic);
    ecl.y().atan2(ecl.x())
}

/// `diff^T C^-1 diff`, solved on the correlation matrix so tiny (e.g. Gaia, ~1e-20 AU^2)
/// covariances do not trip the absolute pivot threshold of `Mat6::solve`.
fn mahalanobis2(diff: Vec6, cov: &Mat6) -> f64 {
    let s: [f64; 6] = std::array::from_fn(|k| cov.0[k][k].sqrt());
    assert!(
        s.iter().all(|&x| x > 0.0 && x.is_finite()),
        "covariance diagonal {s:?}"
    );
    let corr = Mat6(std::array::from_fn(|i| {
        std::array::from_fn(|j| cov.0[i][j] / (s[i] * s[j]))
    }));
    let z = Vec6(std::array::from_fn(|k| diff.0[k] / s[k]));
    let sol = corr.solve(z).expect("invertible correlation matrix");
    z.dot(sol)
}

fn diff6(a: &CartesianElements, b: &CartesianElements) -> Vec6 {
    let b = b.in_frame(a.frame);
    Vec6::from_pos_vel(a.pos - b.pos, a.vel - b.vel)
}

fn assert_valid_ensemble(ens: &OrbitEnsemble, what: &str) {
    assert!(!ens.samples.is_empty(), "{what}: empty ensemble");
    let wsum: f64 = ens.samples.iter().map(|s| s.weight).sum();
    assert!((wsum - 1.0).abs() < 1e-9, "{what}: weights sum to {wsum}");
    for s in &ens.samples {
        assert!(
            s.weight.is_finite() && s.weight >= 0.0,
            "{what}: bad weight {}",
            s.weight
        );
        assert!(s.chi2.is_finite(), "{what}: non-finite chi2");
        let c = s
            .orbit
            .to_cartesian(Frame::Equatorial)
            .expect("sample cartesian");
        assert!(c.pos.norm().is_finite() && c.vel.norm().is_finite());
    }
    assert!(ens.best_chi2.is_finite(), "{what}: best_chi2 not finite");
}

/// Generate light-time corrected, noisy topocentric observations of `truth` (at `epoch`).
#[allow(clippy::too_many_arguments)]
fn synth_tracklet(
    desig: &str,
    truth: &CartesianElements,
    epoch: Epoch,
    times: &[(Epoch, &str)],
    sigma_rad: f64,
    cat: &ObservatoryCatalog,
    ephem: &AnalyticalEphemeris,
    prop: &dyn Propagator,
    rng: &mut ChaCha8Rng,
) -> ObservationSet {
    let obs = times
        .iter()
        .map(|&(t, code)| {
            let site = cat.get(code).expect("site");
            let observer =
                observer_heliocentric_state(site, t, ephem, Frame::Equatorial).expect("observer");
            let (ra, dec) = predict_sky(truth, epoch, t, &observer, prop, true).expect("predict");
            let dra = sigma_rad * std_normal(rng) / dec.cos();
            let ddec = sigma_rad * std_normal(rng);
            make_obs(desig, t, wrap_two_pi(ra + dra), dec + ddec, sigma_rad, code)
        })
        .collect();
    ObservationSet::new(desig, obs)
}

// ---------------------------------------------------------------------------
// 1. Real data: 2008 KV42 ("Drac")
// ---------------------------------------------------------------------------

#[test]
fn test_real_2008_kv42_discovery_ranging_and_lsl() {
    let ranging_path = fixture_path("tests/fixtures/K08K42V_ranging.mpc");
    let lsl_path = fixture_path("tests/fixtures/K08K42V_lsl.mpc");
    let ranging_sets = parse_mpc80_file(&ranging_path).expect("parse K08K42V_ranging.mpc");
    let lsl_sets = parse_mpc80_file(&lsl_path).expect("parse K08K42V_lsl.mpc");
    assert_eq!(ranging_sets.len(), 1);
    assert_eq!(lsl_sets.len(), 1);
    let disc = &ranging_sets[0];
    let lsl = &lsl_sets[0];
    assert_eq!(disc.observations.len(), 3);
    assert_eq!(lsl.observations.len(), 15);
    assert_eq!(disc.designation, "2008 KV42");

    let cat = obscode_catalog();
    assert!(cat.contains("568") && cat.contains("807") && cat.contains("696"));
    let ephem = AnalyticalEphemeris::new();
    let disc_obs = ground_observers(disc, &cat, &ephem);
    let lsl_obs = ground_observers(lsl, &cat, &ephem);
    for o in disc_obs.iter().chain(lsl_obs.iter()) {
        let r = o.pos_helio.norm();
        assert!(
            (0.98..1.02).contains(&r),
            "observer heliocentric distance {r}"
        );
    }

    // --- Statistical ranging on the 3-observation discovery arc ---------------
    let two_body = UniversalTwoBody::new(GM_SUN);
    let epoch = lsl.observations[0].epoch;
    let rcfg = RangingConfig {
        method: RangingMethod::Automatic,
        n_samples: 300,
        max_trials: 40_000,
        rho1_bounds: (5.0, 80.0),
        seed: 2008,
        ..RangingConfig::default()
    };
    let ens = statistical_ranging(disc, &disc_obs, epoch, &two_body, &rcfg).expect("ranging");
    assert_valid_ensemble(&ens, "KV42 discovery ranging");
    assert!(
        ens.best_chi2 < 10.0,
        "discovery ranging best chi2 = {}",
        ens.best_chi2
    );
    let (rho_lo, rho_hi) = ens
        .samples
        .iter()
        .fold((f64::MAX, f64::MIN), |(lo, hi), s| {
            (lo.min(s.rho1_au), hi.max(s.rho1_au))
        });
    println!(
        "KV42 discovery ranging: {} samples, best chi2 {:.3}, rho1 in [{rho_lo:.2}, {rho_hi:.2}] AU, acceptance {:.4}",
        ens.samples.len(),
        ens.best_chi2,
        ens.acceptance_rate
    );

    // --- Ranging on the 38-day arc (bounds seeded by the discovery posterior) --
    let rcfg_lsl = RangingConfig {
        method: RangingMethod::Automatic,
        n_samples: 200,
        max_trials: 100_000,
        rho1_bounds: ((0.8 * rho_lo).max(5.0), (1.2 * rho_hi).min(80.0)),
        seed: 42,
        ..RangingConfig::default()
    };
    let ens_lsl =
        statistical_ranging(lsl, &lsl_obs, epoch, &two_body, &rcfg_lsl).expect("lsl ranging");
    assert_valid_ensemble(&ens_lsl, "KV42 38-day ranging");
    let best = ens_lsl
        .samples
        .iter()
        .min_by(|a, b| a.chi2.total_cmp(&b.chi2))
        .expect("best sample");
    let start = best
        .orbit
        .to_cartesian(Frame::Equatorial)
        .expect("best sample state");

    // --- Simplex polish (two-body) then N-body IAS15 differential correction ---
    let simplex = simplex_optimize(
        &start,
        epoch,
        lsl,
        &lsl_obs,
        &two_body,
        &SimplexConfig::default(),
    )
    .expect("simplex");
    assert!(simplex.chi2 <= best.chi2 * (1.0 + 1e-9) + 1e-9);

    let force = NBodyForceModel::new(&ephem, ForceConfig::default(), Frame::Equatorial);
    let ias15 = GaussRadau15::new(&force);
    let fit = differential_correction(
        &simplex.state,
        epoch,
        lsl,
        &lsl_obs,
        &ias15,
        &LeastSquaresConfig::default(),
    )
    .expect("IAS15 differential correction");
    let kep = cartesian_to_keplerian(&fit.state.in_frame(Frame::Ecliptic), GM_SUN).expect("kep");
    println!(
        "KV42 LSQ (IAS15 N-body): converged={} iters={} rms={:.3}\" chi2_red={:.3} a={:.2} AU e={:.3} i={:.2} deg, active {}/{}",
        fit.converged,
        fit.iterations,
        fit.rms_arcsec,
        fit.reduced_chi2,
        kep.a,
        kep.e,
        kep.i * RAD_TO_DEG,
        fit.active_mask.iter().filter(|&&b| b).count(),
        fit.active_mask.len()
    );
    assert!(fit.converged, "differential correction did not converge");
    assert!(fit.rms_arcsec < 1.5, "post-fit RMS {:.3}\"", fit.rms_arcsec);
    assert!(fit.active_mask.iter().filter(|&&b| b).count() >= 12);
    let r = fit.state.pos.norm();
    assert!((25.0..50.0).contains(&r), "heliocentric distance {r} AU");
    assert!(
        kep.i > 90.0 * DEG_TO_RAD,
        "KV42 must be retrograde, i = {} deg",
        kep.i * RAD_TO_DEG
    );
    assert!(
        (kep.i * RAD_TO_DEG - 103.4).abs() < 5.0,
        "inclination {} deg",
        kep.i * RAD_TO_DEG
    );
    for (k, row) in fit.covariance.0.iter().enumerate() {
        assert!(row[k] > 0.0 && row[k].is_finite());
    }
}

// ---------------------------------------------------------------------------
// 2. Synthetic main-belt asteroid: ADES -> ranging -> linking -> LSQ -> VoV
// ---------------------------------------------------------------------------

#[test]
fn test_full_stack_synthetic_short_arc_ranging_lsq_vov_linking() {
    let cat = obscode_catalog();
    let ephem = AnalyticalEphemeris::new();
    let force = NBodyForceModel::new(&ephem, ForceConfig::default(), Frame::Equatorial);
    let ias15 = GaussRadau15::new(&force);
    let two_body = UniversalTwoBody::new(GM_SUN);
    let mut rng = ChaCha8Rng::seed_from_u64(0xA57E_201D);

    let t0 = Epoch::from_mjd(61_000.0, TimeScale::Tt);
    let earth = ephem
        .body_state_heliocentric(Body::Earth, t0, Frame::Equatorial)
        .expect("earth");
    let lon = ecliptic_longitude(earth.pos());
    let kep = kepler_at_longitude(
        2.7,
        0.15,
        12.0 * DEG_TO_RAD,
        80.0 * DEG_TO_RAD,
        30.0 * DEG_TO_RAD,
        lon,
    );
    let truth = keplerian_to_cartesian(&kep, GM_SUN)
        .expect("truth")
        .in_frame(Frame::Equatorial);

    let sigma = 0.15 * ARCSEC_TO_RAD;
    let t1: Vec<(Epoch, &str)> = (0..4)
        .map(|k| {
            (
                t0.add_days(k as f64),
                if k % 2 == 0 { "F51" } else { "G96" },
            )
        })
        .collect();
    let t2: Vec<(Epoch, &str)> = (0..4)
        .map(|k| {
            (
                t0.add_days(18.0 + 0.02 * k as f64),
                if k % 2 == 0 { "G96" } else { "F51" },
            )
        })
        .collect();
    let trk1 = synth_tracklet(
        "2026 TA1", &truth, t0, &t1, sigma, &cat, &ephem, &ias15, &mut rng,
    );
    let trk2 = synth_tracklet(
        "2026 TB2", &truth, t0, &t2, sigma, &cat, &ephem, &ias15, &mut rng,
    );

    // Decoy: a different main-belt asteroid about 4 degrees away, same epochs.
    let kep_d = kepler_at_longitude(
        2.3,
        0.08,
        4.0 * DEG_TO_RAD,
        150.0 * DEG_TO_RAD,
        200.0 * DEG_TO_RAD,
        lon + 4.0 * DEG_TO_RAD,
    );
    let decoy_truth = keplerian_to_cartesian(&kep_d, GM_SUN)
        .expect("decoy")
        .in_frame(Frame::Equatorial);
    let decoy = synth_tracklet(
        "2026 TD9",
        &decoy_truth,
        t0,
        &t2,
        sigma,
        &cat,
        &ephem,
        &ias15,
        &mut rng,
    );

    // --- ADES PSV round trip -----------------------------------------------------
    let roundtrip = |set: &ObservationSet| -> ObservationSet {
        let psv = write_ades_psv(set);
        let mut parsed = parse_ades_psv(&psv).expect("parse ADES PSV");
        assert_eq!(parsed.len(), 1);
        let back = parsed.remove(0);
        assert_eq!(back.observations.len(), set.observations.len());
        for (a, b) in set.observations.iter().zip(&back.observations) {
            assert_eq!(a.obs_code, b.obs_code);
            assert!((a.epoch.mjd_tt() - b.epoch.mjd_tt()).abs() < 1e-8);
            assert!((a.ra_rad - b.ra_rad).abs() < 0.01 * ARCSEC_TO_RAD);
            assert!((a.dec_rad - b.dec_rad).abs() < 0.01 * ARCSEC_TO_RAD);
            assert!((a.sigma_ra_rad - b.sigma_ra_rad).abs() < 1e-3 * ARCSEC_TO_RAD);
        }
        back
    };
    let trk1 = roundtrip(&trk1);
    let trk2 = roundtrip(&trk2);
    let decoy = roundtrip(&decoy);
    let obs1 = ground_observers(&trk1, &cat, &ephem);
    let obs2 = ground_observers(&trk2, &cat, &ephem);
    let obs_d = ground_observers(&decoy, &cat, &ephem);

    // --- Ranging on tracklet 1 ----------------------------------------------------
    let ep = t0.add_days(1.5);
    let rcfg = RangingConfig {
        method: RangingMethod::Automatic,
        n_samples: 500,
        max_trials: 150_000,
        rho1_bounds: (0.05, 6.0),
        seed: 7,
        ..RangingConfig::default()
    };
    let ens = statistical_ranging(&trk1, &obs1, ep, &two_body, &rcfg).expect("ranging trk1");
    assert_valid_ensemble(&ens, "synthetic ranging");
    let truth_ep = ias15.propagate_state(&truth, t0, ep).expect("truth at ep");
    let states: Vec<CartesianElements> = ens
        .samples
        .iter()
        .map(|s| s.orbit.to_cartesian(Frame::Equatorial).expect("cart"))
        .collect();
    let truth_v = truth_ep.to_vec6();
    for (k, &truth_k) in truth_v.0.iter().enumerate() {
        let (lo, hi) = states.iter().fold((f64::MAX, f64::MIN), |(lo, hi), s| {
            let x = s.to_vec6().0[k];
            (lo.min(x), hi.max(x))
        });
        let margin = 0.1 * (hi - lo) + if k < 3 { 1e-4 } else { 1e-6 };
        assert!(
            truth_k >= lo - margin && truth_k <= hi + margin,
            "truth component {k} = {truth_k} outside posterior envelope [{lo}, {hi}]",
        );
    }
    println!(
        "synthetic ranging: {} samples, best chi2 {:.3}, trials {}",
        ens.samples.len(),
        ens.best_chi2,
        ens.n_trials
    );

    // --- Ephemeris linking: tracklet 2 vs decoy --------------------------------
    let lcfg = EphemerisLinkingConfig::default();
    let ranked = ephemeris_linking(std::slice::from_ref(&ens), &trk2, &obs2, &two_body, &lcfg)
        .expect("linking");
    assert_eq!(ranked.len(), 1);
    let good = &ranked[0];
    let bad =
        ephemeris_link_pair(&ens, 0, &decoy, &obs_d, 1, &two_body, &lcfg).expect("decoy link");
    println!(
        "linking: true score {:.4} min_chi2 {:.3e} logZ {:.3e} | decoy score {:.4} min_chi2 {:.3e} logZ {:.3e}",
        good.match_score, good.min_chi2, good.log_evidence, bad.match_score, bad.min_chi2, bad.log_evidence
    );
    assert!(
        good.match_score > bad.match_score,
        "true link must outrank decoy"
    );
    assert!(
        good.min_chi2 * 100.0 < bad.min_chi2,
        "decoy should be dramatically worse"
    );
    assert!(good.best_angular_sep_arcsec < bad.best_angular_sep_arcsec);
    assert!(bad.log_evidence <= good.log_evidence);

    // --- Least squares on tracklets 1 + 2 with IAS15 ---------------------------
    let mut all = trk1.observations.clone();
    all.extend(trk2.observations.iter().cloned().map(|mut o| {
        o.designation = trk1.designation.clone();
        o
    }));
    let combined = ObservationSet::new(trk1.designation.clone(), all);
    let obs_c = ground_observers(&combined, &cat, &ephem);
    let best = ens
        .samples
        .iter()
        .min_by(|a, b| a.chi2.total_cmp(&b.chi2))
        .expect("best");
    let start = best.orbit.to_cartesian(Frame::Equatorial).expect("start");
    let lcfg_lsq = LeastSquaresConfig {
        outlier_rejection: false,
        ..LeastSquaresConfig::default()
    };
    let fit =
        differential_correction(&start, ep, &combined, &obs_c, &ias15, &lcfg_lsq).expect("LSQ");
    let d2 = mahalanobis2(diff6(&fit.state, &truth_ep), &fit.covariance);
    println!(
        "synthetic LSQ: converged={} rms={:.3}\" chi2_red={:.3} mahalanobis^2={:.3} |dr|={:.3e} AU",
        fit.converged,
        fit.rms_arcsec,
        fit.reduced_chi2,
        d2,
        (fit.state.pos - truth_ep.pos).norm()
    );
    assert!(fit.converged);
    assert!(d2 < 25.0, "truth outside 3-sigma: Mahalanobis^2 = {d2}");
    assert!(
        fit.reduced_chi2 > 0.02 && fit.reduced_chi2 < 5.0,
        "reduced chi2 {}",
        fit.reduced_chi2
    );
    assert!(fit.rms_arcsec < 0.5);

    // --- Volume of Variation ---------------------------------------------------
    let vcfg = VovConfig {
        mode: VovMode::Full6D { n_samples: 200 },
        seed: Some(11),
        ..VovConfig::default()
    };
    let vov = volume_of_variation(
        &fit.state,
        ep,
        &fit.covariance,
        &combined,
        &obs_c,
        &ias15,
        &vcfg,
    )
    .expect("VoV");
    assert_valid_ensemble(&vov.ensemble, "VoV");
    assert!(vov.ensemble.samples.len() >= 50);
    for k in 0..6 {
        assert!(vov.pos_bounds_sigma[k] > 0.0 && vov.neg_bounds_sigma[k] > 0.0);
    }
    for s in &vov.ensemble.samples {
        assert!(s.chi2 - vov.chi2_nominal < 10.0 * vcfg.delta_chi2_max + 1.0);
    }
}

// ---------------------------------------------------------------------------
// 3. Hyperbolic interstellar object
// ---------------------------------------------------------------------------

#[test]
fn test_hyperbolic_interstellar_orbit_end_to_end() {
    let t0 = Epoch::from_mjd(58_050.0, TimeScale::Tt);
    let t1 = t0.add_days(60.0);
    let com = CometaryElements {
        q: 0.255,
        e: 1.20,
        i: 122.7 * DEG_TO_RAD,
        omega_node: 24.6 * DEG_TO_RAD,
        arg_peri: 241.7 * DEG_TO_RAD,
        tp_mjd_tt: 58_006.99,
    };
    let st0 = cometary_to_cartesian(&com, t0, GM_SUN).expect("cometary -> cartesian");

    // Element round trips.
    let com_back = cartesian_to_cometary(&st0, t0, GM_SUN).expect("cartesian -> cometary");
    let st_c = cometary_to_cartesian(&com_back, t0, GM_SUN).expect("cometary -> cartesian 2");
    assert!((st_c.pos - st0.pos).norm() < 1e-11);
    assert!((st_c.vel - st0.vel).norm() < 1e-11);
    assert!((com_back.q - com.q).abs() < 1e-11 && (com_back.e - com.e).abs() < 1e-11);
    let kep = cartesian_to_keplerian(&st0, GM_SUN).expect("cartesian -> keplerian");
    assert!(
        kep.a < 0.0 && kep.e > 1.0,
        "hyperbolic keplerian a={} e={}",
        kep.a,
        kep.e
    );
    let st_k = keplerian_to_cartesian(&kep, GM_SUN).expect("keplerian -> cartesian");
    assert!((st_k.pos - st0.pos).norm() < 1e-11);
    assert!((st_k.vel - st0.vel).norm() < 1e-11);
    assert!((kep.a * (1.0 - kep.e) - com.q).abs() < 1e-11);

    // Three propagators under the same two-body force.
    let force = TwoBodyForceModel { mu: GM_SUN };
    let ub = UniversalTwoBody::new(GM_SUN)
        .propagate_state(&st0, t0, t1)
        .expect("universal");
    let ias = GaussRadau15::new(&force)
        .propagate_state(&st0, t0, t1)
        .expect("ias15");
    let bs = BulirschStoer::new(&force)
        .with_tolerance(1e-14)
        .propagate_state(&st0, t0, t1)
        .expect("bulirsch-stoer");
    let d_ias = (ias.pos - ub.pos).norm();
    let d_bs = (bs.pos - ub.pos).norm();
    println!("hyperbolic 60 d: |IAS15-universal| = {d_ias:.3e} AU, |BS-universal| = {d_bs:.3e} AU");
    assert!(d_ias < 1e-10, "IAS15 vs universal {d_ias:e}");
    assert!(d_bs < 1e-10, "BS vs universal {d_bs:e}");
    assert!((ias.vel - ub.vel).norm() < 1e-11);
    // Hyperbolic invariants preserved.
    let com1 = cartesian_to_cometary(&ub, t1, GM_SUN).expect("cometary at t1");
    assert!((com1.q - com.q).abs() < 1e-10 && (com1.e - com.e).abs() < 1e-10);
    assert!((com1.tp_mjd_tt - com.tp_mjd_tt).abs() < 1e-8);

    // Topocentric ephemerides + sky-plane covariance ellipse.
    let cat = obscode_catalog();
    let ephem = AnalyticalEphemeris::new();
    let site = cat.get("F51").expect("F51");
    let prop = UniversalTwoBody::new(GM_SUN);
    let st0_eq = st0.in_frame(Frame::Equatorial);
    let mut cov0 = Mat6::ZERO;
    for k in 0..3 {
        cov0.0[k][k] = 1e-8;
        cov0.0[k + 3][k + 3] = 1e-12;
    }
    for day in [0.0, 10.0, 20.0, 40.0, 60.0] {
        let t = t0.add_days(day);
        let obs =
            observer_heliocentric_state(site, t, &ephem, Frame::Equatorial).expect("observer");
        let pt = compute_ephemeris_barycentric(
            t,
            &obs,
            22.1,
            0.15,
            &ephem,
            |t_emit| Ok(prop.propagate_state(&st0_eq, t0, t_emit)?.to_vec6()),
            false,
            false,
        )
        .expect("barycentric ephemeris");
        let lt = pt.light_time_days;
        let st = prop
            .propagate_state(&st0_eq, t0, t.add_days(-lt))
            .expect("prop lt");
        let (ra, dec, delta_au) =
            predict_sky_with_range(&st0_eq, t0, t, &obs, &prop, true).expect("predict");
        let sep = ((pt.dec_rad - dec).powi(2) + ((pt.ra_rad - ra) * dec.cos()).powi(2)).sqrt();
        assert!(
            sep < 1e-3 * ARCSEC_TO_RAD,
            "barycentric ephemeris vs predict_sky differ by {sep:e} rad"
        );
        assert!((pt.delta_au - delta_au).abs() < 1e-9);
        assert!((pt.r_helio_au - st.pos.norm()).abs() < 1e-6);

        let (_, stm) = prop
            .propagate_with_stm(&st0_eq, t0, t.add_days(-lt))
            .expect("stm");
        let cov_t = stm.mul_mat(cov0).mul_mat(stm.transpose());
        let sky =
            project_covariance_to_sky(&pt, st.pos - obs.pos_helio, st.vel - obs.vel_helio, cov_t)
                .expect("sky covariance");
        assert!(sky.semi_major_rad >= sky.semi_minor_rad && sky.semi_minor_rad > 0.0);
        assert!(sky.semi_major_rad.is_finite());
        assert!((0.0..std::f64::consts::PI).contains(&sky.pos_angle_rad));
        assert!(sky.corr_ra_dec.abs() <= 1.0);
        println!(
            "  day {day:>4}: RA {:.4} Dec {:+.4} deg, delta {:.3} AU, ellipse {:.2}\" x {:.2}\" PA {:.1} deg",
            pt.ra_rad * RAD_TO_DEG,
            pt.dec_rad * RAD_TO_DEG,
            pt.delta_au,
            sky.semi_major_rad / ARCSEC_TO_RAD,
            sky.semi_minor_rad / ARCSEC_TO_RAD,
            sky.pos_angle_rad * RAD_TO_DEG
        );
    }
}

// ---------------------------------------------------------------------------
// 4. Earth close approach with IAS15
// ---------------------------------------------------------------------------

#[test]
fn test_apophis_close_approach_ias15() {
    let ephem = AnalyticalEphemeris::new();
    let force = NBodyForceModel::new(&ephem, ForceConfig::default(), Frame::Equatorial);
    let ias15 = GaussRadau15::new(&force);

    // Encounter geometry at t_ca: 0.02 AU from Earth, ~6 km/s relative speed.
    let t_ca = Epoch::from_mjd(62_240.0, TimeScale::Tt);
    let earth = ephem
        .body_state_heliocentric(Body::Earth, t_ca, Frame::Equatorial)
        .expect("earth");
    let r_hat = earth.pos() / earth.pos().norm();
    let v_hat = earth.vel() / earth.vel().norm();
    let n_hat = r_hat.cross(v_hat);
    let enc = CartesianElements::new(
        earth.pos() + n_hat * 0.02,
        earth.vel() + r_hat * 0.0025 + v_hat * 0.0020,
        Frame::Equatorial,
    );
    let two_body = UniversalTwoBody::new(GM_SUN);
    let t0 = t_ca.add_days(-30.0);
    let t1 = t_ca.add_days(30.0);
    let st0 = two_body
        .propagate_state(&enc, t_ca, t0)
        .expect("back to t0");

    let (st1, cas) = ias15
        .propagate_with_close_approaches(&st0, t0, t1, &ephem, &[Body::Earth, Body::Moon], 0.05)
        .expect("propagate with close approaches");
    let earth_ca = cas
        .iter()
        .filter(|c| c.body == Body::Earth)
        .min_by(|a, b| a.distance_au.total_cmp(&b.distance_au))
        .expect("Earth close approach detected");
    println!(
        "close approach: Earth at MJD {:.4}, {:.5} AU, v_rel {:.3} km/s ({} events)",
        earth_ca.epoch.mjd_tt(),
        earth_ca.distance_au,
        earth_ca.rel_vel_au_day * statorb_core::AU_KM / statorb_core::DAY_SEC,
        cas.len()
    );
    assert!(earth_ca.distance_au < 0.05);
    assert!(earth_ca.distance_au > 0.005);
    assert!(earth_ca.epoch.sub_days(t_ca).abs() < 3.0);

    let plain = ias15.propagate_state(&st0, t0, t1).expect("plain");
    assert!((plain.pos - st1.pos).norm() < 1e-9);
    let back = ias15.propagate_state(&st1, t1, t0).expect("backward");
    let dr = (back.pos - st0.pos).norm();
    let dv = (back.vel - st0.vel).norm();
    println!("time reversibility: |dr| = {dr:.3e} AU, |dv| = {dv:.3e} AU/d");
    assert!(dr < 1e-9, "forward/backward mismatch {dr:e} AU");
    assert!(dv < 1e-10);
}

// ---------------------------------------------------------------------------
// 5. Gaia DR4 correlated astrometry
// ---------------------------------------------------------------------------

#[test]
fn test_gaia_dr4_correlated_lsq() {
    let ephem = AnalyticalEphemeris::new();
    let force = NBodyForceModel::new(&ephem, ForceConfig::default(), Frame::Equatorial);
    let ias15 = GaussRadau15::new(&force);
    let mut rng = ChaCha8Rng::seed_from_u64(0x006A_1AD4);

    let t_ref = Epoch::from_iso8601("2024-03-01T00:00:00.000Z").expect("iso");
    let earth0 = ephem
        .body_state_heliocentric(Body::Earth, t_ref, Frame::Equatorial)
        .expect("earth");
    let kep = kepler_at_longitude(
        2.45,
        0.12,
        9.0 * DEG_TO_RAD,
        300.0 * DEG_TO_RAD,
        45.0 * DEG_TO_RAD,
        ecliptic_longitude(earth0.pos()) + 70.0 * DEG_TO_RAD,
    );
    let truth = keplerian_to_cartesian(&kep, GM_SUN)
        .expect("truth")
        .in_frame(Frame::Equatorial);

    let sigma_mas = 1.0;
    let corr = 0.85;
    let sigma = sigma_mas * 1e-3 * ARCSEC_TO_RAD;
    let mut csv = String::from(
        "# synthetic Gaia DR4 SSO epoch astrometry\n\
         number_mp,denomination,epoch_utc,ra,dec,ra_error_random,dec_error_random,ra_dec_corr_random,g_mag,x_gaia,y_gaia,z_gaia\n",
    );
    // Gaia-like scan pattern: pairs of transits 6 h apart, repeated over ~70 days.
    let offsets: Vec<f64> = [
        0.0, 0.25, 9.5, 9.75, 21.0, 21.25, 33.5, 33.75, 47.0, 47.25, 70.0, 70.25,
    ]
    .to_vec();
    for &dt in &offsets {
        let iso = t_ref
            .add_days(dt)
            .to_iso8601_with_precision(TimeScale::Utc, 6);
        let t = Epoch::from_iso8601(&iso).expect("reparse iso");
        let earth = ephem
            .body_state_heliocentric(Body::Earth, t, Frame::Equatorial)
            .expect("earth");
        // Gaia at Sun-Earth L2: ~0.01 AU anti-sunward of Earth.
        let gaia_pos = earth.pos() * (1.0 + 0.01 / earth.pos().norm());
        let observer = ObserverState::new(t, gaia_pos, earth.vel(), Frame::Equatorial);
        let (ra, dec) = predict_sky(&truth, t_ref, t, &observer, &ias15, true).expect("predict");
        let z1 = std_normal(&mut rng);
        let z2 = std_normal(&mut rng);
        let e_ra = sigma * z1;
        let e_dec = sigma * (corr * z1 + (1.0 - corr * corr).sqrt() * z2);
        let ra_deg = wrap_two_pi(ra + e_ra / dec.cos()) * RAD_TO_DEG;
        let dec_deg = (dec + e_dec) * RAD_TO_DEG;
        csv.push_str(&format!(
            ",2024 GA1,{iso},{ra_deg:.12},{dec_deg:.12},{sigma_mas},{sigma_mas},{corr},17.8,{:.12},{:.12},{:.12}\n",
            gaia_pos.x(),
            gaia_pos.y(),
            gaia_pos.z()
        ));
    }

    let sets = parse_gaia_csv(&csv).expect("parse Gaia CSV");
    assert_eq!(sets.len(), 1);
    let set = &sets[0];
    assert_eq!(set.observations.len(), offsets.len());
    for o in &set.observations {
        assert_eq!(o.obs_code, "258");
        assert!(o.observer_offset_is_heliocentric);
        assert!((o.corr_ra_dec - corr).abs() < 1e-12);
        assert!((o.sigma_ra_rad - sigma).abs() < 1e-15);
    }
    let observers: Vec<ObserverState> = set
        .observations
        .iter()
        .map(|o| {
            let earth = ephem
                .body_state_heliocentric(Body::Earth, o.epoch, Frame::Equatorial)
                .expect("earth");
            ObserverState::new(
                o.epoch,
                o.observer_offset_au.expect("gaia position"),
                earth.vel(),
                Frame::Equatorial,
            )
        })
        .collect();

    let start = CartesianElements::new(
        truth.pos + Vec3::new(2e-5, -1e-5, 1.5e-5),
        truth.vel + Vec3::new(-2e-7, 1e-7, 3e-7),
        Frame::Equatorial,
    );
    let cfg = LeastSquaresConfig {
        outlier_rejection: false,
        ..LeastSquaresConfig::default()
    };
    let fit =
        differential_correction(&start, t_ref, set, &observers, &ias15, &cfg).expect("Gaia LSQ");
    let d2 = mahalanobis2(diff6(&fit.state, &truth), &fit.covariance);
    let sig_pos = (fit.covariance.0[0][0] + fit.covariance.0[1][1] + fit.covariance.0[2][2]).sqrt();
    println!(
        "Gaia LSQ: converged={} rms={:.3} mas chi2_red={:.3} mahalanobis^2={:.3} sigma_pos={:.3e} AU |dr|={:.3e} AU",
        fit.converged,
        fit.rms_arcsec * 1e3,
        fit.reduced_chi2,
        d2,
        sig_pos,
        (fit.state.pos - truth.pos).norm()
    );
    assert!(fit.converged);
    assert!(fit.rms_arcsec < 0.010, "RMS {} mas", fit.rms_arcsec * 1e3);
    assert!(d2 < 25.0, "Mahalanobis^2 {d2}");
    assert!(sig_pos < 1e-6, "position sigma {sig_pos:e} AU");
    assert!((fit.state.pos - truth.pos).norm() < 5.0 * sig_pos + 1e-12);
    assert!(fit.reduced_chi2 < 4.0);
}
