//! Integration tests for `statorb_inversion::survey_link` (HelioLinC3D + Admissible Region)
//! and `statorb_inversion::smc` (Tempered SMC + Cholesky-preconditioned HMC).

#![forbid(unsafe_code)]

use statorb_inversion::{lsq, smc, survey_link, OrbitEnsemble, SampleOrbit};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use statorb_core::constants::{wrap_pi, wrap_two_pi, ARCSEC_TO_RAD, DEG_TO_RAD, GM_SUN};
use statorb_core::{
    CartesianElements, Epoch, Frame, KeplerianElements, Orbit, OrbitalElements, TimeScale, Vec3,
    Vec6,
};
use statorb_dynamics::UniversalTwoBody;
use statorb_ephem::{AnalyticalEphemeris, Body, ObserverState, PlanetaryEphemeris};
use statorb_io::{Observation, ObservationSet};
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use crate::lsq::{differential_correction, predict_sky_with_range, LeastSquaresConfig};
use crate::smc::{hmc_orbit_sampler, smc_orbit_inversion, HmcConfig, SmcConfig};
use crate::survey_link::{
    admissible_region_bounds, admissible_region_rho_dot_bounds, build_tracklet,
    heliolinc_link_tracklets, HelioLinCConfig, Tracklet,
};

// ---------------------------------------------------------------------------
// Synthetic survey & astrometry test helpers
// ---------------------------------------------------------------------------

fn sample_gaussian<R: Rng>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().clamp(1e-300, 1.0 - f64::EPSILON);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
}

fn earth_observer_at(ephem: &AnalyticalEphemeris, epoch: Epoch) -> ObserverState {
    let v = ephem
        .body_state_heliocentric(Body::Earth, epoch, Frame::Ecliptic)
        .expect("analytical Earth state");
    ObserverState::new(epoch, v.pos(), v.vel(), Frame::Ecliptic)
}

fn make_observation(
    designation: &str,
    epoch: Epoch,
    ra_rad: f64,
    dec_rad: f64,
    sigma_arcsec: f64,
) -> Observation {
    let sigma = sigma_arcsec * ARCSEC_TO_RAD;
    Observation {
        designation: designation.to_string(),
        epoch,
        ra_rad: wrap_two_pi(ra_rad),
        dec_rad,
        sigma_ra_rad: sigma,
        sigma_dec_rad: sigma,
        corr_ra_dec: 0.0,
        mag: Some(20.0),
        mag_band: Some("V".to_string()),
        mag_sigma: Some(0.1),
        obs_code: "500".to_string(),
        catalog_code: None,
        observer_offset_au: None,
        observer_offset_is_heliocentric: false,
        active: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn simulate_tracklet_from_orbit(
    id: usize,
    designation: &str,
    state: &CartesianElements,
    state_epoch: Epoch,
    t_start: Epoch,
    n_obs: usize,
    cadence_hours: f64,
    sigma_arcsec: f64,
    ephem: &AnalyticalEphemeris,
    prop: &UniversalTwoBody,
    rng: &mut ChaCha8Rng,
) -> (Tracklet, Vec<ObserverState>) {
    let sigma_rad = sigma_arcsec * ARCSEC_TO_RAD;
    let mut obs_list = Vec::with_capacity(n_obs);
    let mut st_list = Vec::with_capacity(n_obs);
    for k in 0..n_obs {
        let t = t_start.add_days(k as f64 * cadence_hours / 24.0);
        let obs_st = earth_observer_at(ephem, t);
        let (ra, dec, _rho) =
            predict_sky_with_range(state, state_epoch, t, &obs_st, prop, true).expect("predict");
        let noise_ra = sample_gaussian(rng) * sigma_rad / dec.cos().abs().max(0.1);
        let noise_dec = sample_gaussian(rng) * sigma_rad;
        obs_list.push(make_observation(
            designation,
            t,
            ra + noise_ra,
            dec + noise_dec,
            sigma_arcsec,
        ));
        st_list.push(obs_st);
    }
    let obs_set = ObservationSet::new(designation, obs_list);
    let trk = build_tracklet(id, &obs_set, &st_list).expect("build_tracklet");
    (trk, st_list)
}

fn keplerian_to_equatorial(kep: KeplerianElements, epoch: Epoch) -> CartesianElements {
    let orb = Orbit::new("syn", epoch, OrbitalElements::Keplerian(kep));
    orb.to_cartesian(Frame::Equatorial)
        .expect("keplerian to equatorial")
}

// ---------------------------------------------------------------------------
// Test 1: Tracklet builder (including RA 0/2pi wrap) & Admissible Region exactness
// ---------------------------------------------------------------------------

#[test]
fn test_tracklet_builder_and_admissible_region() {
    let ephem = AnalyticalEphemeris::new();
    let prop = UniversalTwoBody::new(GM_SUN);
    let epoch0 = Epoch::from_calendar(2026, 9, 22.0, TimeScale::Tt).expect("epoch");

    // Place a main-belt asteroid near RA ~ 0 (vernal equinox) so observations cross RA = 0/2pi.
    let earth0 = earth_observer_at(&ephem, epoch0);
    let earth_eq_pos = Frame::rotate_vec3(earth0.pos_helio, earth0.frame, Frame::Equatorial);
    let earth_eq_vel = Frame::rotate_vec3(earth0.vel_helio, earth0.frame, Frame::Equatorial);

    // Put asteroid at +X in equatorial (~RA = 0) at heliocentric distance ~2.6 AU.
    let r0 = Vec3::new(2.6, 0.0005, 0.12);
    let v_circ = (GM_SUN / r0.norm()).sqrt();
    let v0 = Vec3::new(-0.001, -v_circ * 0.96, 0.0015);
    let state0 = CartesianElements::new(r0, v0, Frame::Equatorial);

    let mut obs = Vec::new();
    let mut sts = Vec::new();
    for k in 0..4 {
        let t = epoch0.add_days(k as f64 / 48.0); // 30-min cadence over 1.5 hr
        let st = earth_observer_at(&ephem, t);
        let (ra, dec, _) = predict_sky_with_range(&state0, epoch0, t, &st, &prop, true).expect("p");
        obs.push(make_observation("WRAP", t, ra, dec, 0.1));
        sts.push(st);
    }
    let obs_set = ObservationSet::new("WRAP", obs);
    let trk = build_tracklet(7, &obs_set, &sts).expect("build_tracklet");

    assert_eq!(trk.id, 7);
    let (ra_mid, dec_mid, rho_mid) = predict_sky_with_range(
        &state0,
        epoch0,
        trk.epoch,
        &earth_observer_at(&ephem, trk.epoch),
        &prop,
        true,
    )
    .expect("mid");
    assert!(
        wrap_pi(trk.ra_rad - ra_mid).abs() < 1e-6,
        "RA midpoint mismatch: {} vs {}",
        trk.ra_rad,
        ra_mid
    );
    assert!(
        (trk.dec_rad - dec_mid).abs() < 1e-6,
        "Dec midpoint mismatch: {} vs {}",
        trk.dec_rad,
        dec_mid
    );

    // Check Admissible Region energy exactness at rho_mid.
    let (rd_min, rd_max) =
        admissible_region_rho_dot_bounds(&trk, rho_mid, GM_SUN).expect("bound at true rho");
    assert!(rd_min < rd_max);

    let (sa, ca) = trk.ra_rad.sin_cos();
    let (sd, cd) = trk.dec_rad.sin_cos();
    let u = Vec3::new(cd * ca, cd * sa, sd);
    let u_dot = Vec3::new(
        -cd * sa * trk.ra_dot_rad_day - sd * ca * trk.dec_dot_rad_day,
        cd * ca * trk.ra_dot_rad_day - sd * sa * trk.dec_dot_rad_day,
        cd * trk.dec_dot_rad_day,
    );
    let energy_at = |rhodot: f64| -> f64 {
        let rh = trk.observer_pos_au + u * rho_mid;
        let vh = trk.observer_vel_au_day + u * rhodot + u_dot * rho_mid;
        0.5 * vh.norm_sq() - GM_SUN / rh.norm()
    };

    assert!(
        energy_at(rd_min).abs() < 1e-13,
        "E(rd_min) = {}",
        energy_at(rd_min)
    );
    assert!(
        energy_at(rd_max).abs() < 1e-13,
        "E(rd_max) = {}",
        energy_at(rd_max)
    );
    assert!(energy_at(0.5 * (rd_min + rd_max)) < 0.0);
    assert!(energy_at(rd_min - 1e-3) > 0.0);
    assert!(energy_at(rd_max + 1e-3) > 0.0);

    // True radial velocity at midpoint lies strictly inside the admissible interval.
    let true_rhodot = (v0 - earth_eq_vel).dot((r0 - earth_eq_pos).normalized().expect("norm"));
    assert!(
        true_rhodot > rd_min && true_rhodot < rd_max,
        "true_rhodot={true_rhodot} not in ({rd_min}, {rd_max})"
    );

    // Extremely large topocentric range exceeds escape speed -> None.
    assert!(admissible_region_rho_dot_bounds(&trk, 5000.0, GM_SUN).is_none());

    // Bounding box brackets true (rho, rhodot).
    let bounds = admissible_region_bounds(&trk, GM_SUN, 50.0).expect("admissible_region_bounds");
    assert!(bounds.rho_min_au < rho_mid && rho_mid < bounds.rho_max_au);
    assert!(bounds.rhodot_min_au_day < true_rhodot && true_rhodot < bounds.rhodot_max_au_day);
}

// ---------------------------------------------------------------------------
// Test 2: HelioLinC3D Survey-Scale Linking (15 asteroids = 50 true + 150 clutter = 200 tracklets)
// ---------------------------------------------------------------------------

#[test]
fn test_heliolinc3d_survey_200_tracklets() {
    let ephem = AnalyticalEphemeris::new();
    let prop = UniversalTwoBody::new(GM_SUN);
    let mut rng = ChaCha8Rng::seed_from_u64(20_261_216);

    let survey_start = Epoch::from_calendar(2027, 4, 1.0, TimeScale::Tt).expect("epoch");
    let ref_epoch = survey_start.add_days(6.0);

    // Find Earth's heliocentric ecliptic longitude at ref_epoch so true asteroids are placed
    // near opposition (realistic nighttime wide-field survey).
    let earth_ref = earth_observer_at(&ephem, ref_epoch);
    let earth_lon = earth_ref.pos_helio.y().atan2(earth_ref.pos_helio.x());

    // 15 true asteroids spanning inner, middle, and outer main belt (plus Mars-crosser).
    // 5 observed on 4 nights + 10 observed on 3 nights = 50 true tracklets over 12 days.
    let n_true_asteroids = 15usize;
    let mut tracklets: Vec<Tracklet> = Vec::with_capacity(200);
    let mut all_observers: Vec<Vec<ObserverState>> = Vec::with_capacity(200);
    let mut truth_membership: HashMap<usize, usize> = HashMap::new(); // tracklet_id -> asteroid_idx
    let mut true_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_true_asteroids];

    let mut next_id = 0usize;
    let night_schedules_4: [[f64; 4]; 5] = [
        [0.0, 3.2, 7.1, 11.4],
        [0.4, 4.0, 8.2, 11.8],
        [0.2, 3.8, 7.6, 11.1],
        [0.6, 4.4, 8.0, 11.6],
        [0.1, 3.5, 7.9, 11.9],
    ];
    let night_schedules_3: [[f64; 3]; 10] = [
        [0.3, 5.1, 10.8],
        [0.8, 6.2, 11.5],
        [1.1, 5.8, 11.2],
        [0.5, 4.9, 10.4],
        [1.4, 6.6, 11.7],
        [0.2, 5.5, 11.0],
        [1.0, 6.0, 10.9],
        [0.7, 5.3, 11.3],
        [1.2, 6.4, 11.8],
        [0.9, 5.7, 10.6],
    ];

    for ast_idx in 0..n_true_asteroids {
        let a = 1.65 + (ast_idx as f64) * 0.135; // 1.65 to 3.54 AU
        let e = 0.03 + 0.14 * ((ast_idx * 7 % 11) as f64 / 10.0);
        let inc = (2.0 + 1.1 * ast_idx as f64) * DEG_TO_RAD;
        let node = wrap_two_pi(earth_lon - 0.3 + 0.08 * ast_idx as f64);
        // Place asteroid near opposition longitude at ref_epoch.
        let target_lon = wrap_two_pi(earth_lon + (ast_idx as f64 - 7.0) * 0.05);
        let peri = wrap_two_pi(target_lon - node - 0.15 * ((ast_idx % 5) as f64 - 2.0));
        let mean_anom = wrap_two_pi(target_lon - node - peri);

        let kep = KeplerianElements {
            a,
            e,
            i: inc,
            omega_node: node,
            arg_peri: peri,
            mean_anom,
        };
        let state_ref = keplerian_to_equatorial(kep, ref_epoch);

        let nights: Vec<f64> = if ast_idx < 5 {
            night_schedules_4[ast_idx].to_vec()
        } else {
            night_schedules_3[ast_idx - 5].to_vec()
        };

        for (n_i, &day) in nights.iter().enumerate() {
            let t_start = survey_start.add_days(day);
            let desig = format!("AST{:02}_N{}", ast_idx, n_i);
            let (trk, obs_st) = simulate_tracklet_from_orbit(
                next_id, &desig, &state_ref, ref_epoch, t_start, 3,
                0.5, // 1-hour tracklet (0, 30, 60 min)
                0.15, &ephem, &prop, &mut rng,
            );
            truth_membership.insert(next_id, ast_idx);
            true_sets[ast_idx].insert(next_id);
            tracklets.push(trk);
            all_observers.push(obs_st);
            next_id += 1;
        }
    }
    assert_eq!(tracklets.len(), 50);

    // Generate 150 random clutter tracklets (each from an independent random orbit on a single night).
    for c_idx in 0..150 {
        let a = rng.random_range(1.5..3.6);
        let e = rng.random_range(0.01..0.28);
        let inc = rng.random_range(0.5..25.0) * DEG_TO_RAD;
        let node = rng.random_range(0.0..TAU);
        let peri = rng.random_range(0.0..TAU);
        // Scatter near the opposition hemisphere so clutter genuinely overlaps the survey sky!
        let lon_offset = rng.random_range(-0.6..0.6);
        let mean_anom = wrap_two_pi(earth_lon + lon_offset - node - peri);
        let kep = KeplerianElements {
            a,
            e,
            i: inc,
            omega_node: node,
            arg_peri: peri,
            mean_anom,
        };
        let state_ref = keplerian_to_equatorial(kep, ref_epoch);
        let day = rng.random_range(0.0..12.0);
        let t_start = survey_start.add_days(day);
        let desig = format!("CLUTTER_{:03}", c_idx);
        let (trk, obs_st) = simulate_tracklet_from_orbit(
            next_id, &desig, &state_ref, ref_epoch, t_start, 3, 0.5, 0.15, &ephem, &prop, &mut rng,
        );
        tracklets.push(trk);
        all_observers.push(obs_st);
        next_id += 1;
    }
    assert_eq!(tracklets.len(), 200);

    let cfg = HelioLinCConfig::with_ref_epoch(ref_epoch);
    let linkages =
        heliolinc_link_tracklets(&tracklets, &all_observers, &cfg).expect("heliolinc_link");

    let mut recovered_asteroids: HashSet<usize> = HashSet::new();
    let mut false_positives = 0usize;

    for link in &linkages {
        assert!(
            link.rms_arcsec <= cfg.max_rms_arcsec,
            "linkage RMS {} exceeds max {}",
            link.rms_arcsec,
            cfg.max_rms_arcsec
        );
        assert!(link.tracklet_ids.len() >= cfg.min_tracklets);
        assert!(link.chi2.is_finite());

        let owners: HashSet<Option<usize>> = link
            .tracklet_ids
            .iter()
            .map(|id| truth_membership.get(id).copied())
            .collect();
        if owners.len() == 1 {
            if let Some(Some(ast_idx)) = owners.into_iter().next() {
                recovered_asteroids.insert(ast_idx);
            } else {
                false_positives += 1;
            }
        } else {
            false_positives += 1;
        }
    }

    let recall = recovered_asteroids.len() as f64 / n_true_asteroids as f64;
    eprintln!(
        "[HelioLinC3D] linkages={}, recovered={}/{} ({:.1}%), false_positives={}",
        linkages.len(),
        recovered_asteroids.len(),
        n_true_asteroids,
        100.0 * recall,
        false_positives
    );
    assert_eq!(
        false_positives,
        0,
        "expected 0 false-positive linkages, found {false_positives} (total linkages = {})",
        linkages.len()
    );
    assert!(
        recall >= 0.90,
        "expected >= 90% recall, got {}/{} ({:.1}%)",
        recovered_asteroids.len(),
        n_true_asteroids,
        100.0 * recall
    );
}

// ---------------------------------------------------------------------------
// Test 3: Tempered Sequential Monte Carlo (SMC)
// ---------------------------------------------------------------------------

#[test]
fn test_smc_orbit_inversion_posterior_and_evidence() {
    let ephem = AnalyticalEphemeris::new();
    let prop = UniversalTwoBody::new(GM_SUN);
    let mut rng = ChaCha8Rng::seed_from_u64(1337);

    let epoch0 = Epoch::from_calendar(2027, 6, 15.0, TimeScale::Tt).expect("epoch");
    let true_kep = KeplerianElements {
        a: 2.35,
        e: 0.12,
        i: 8.5 * DEG_TO_RAD,
        omega_node: 75.0 * DEG_TO_RAD,
        arg_peri: 140.0 * DEG_TO_RAD,
        mean_anom: 30.0 * DEG_TO_RAD,
    };
    let true_state = keplerian_to_equatorial(true_kep, epoch0);

    // 14 observations spanning 28 days with 0.25" Gaussian noise.
    let sigma_arcsec = 0.25;
    let sigma_rad = sigma_arcsec * ARCSEC_TO_RAD;
    let mut obs_list = Vec::new();
    let mut observers = Vec::new();
    for k in 0..14 {
        let t = epoch0.add_days(k as f64 * 2.1);
        let obs_st = earth_observer_at(&ephem, t);
        let (ra, dec, _) =
            predict_sky_with_range(&true_state, epoch0, t, &obs_st, &prop, true).expect("sky");
        let n_ra = sample_gaussian(&mut rng) * sigma_rad / dec.cos().abs().max(0.1);
        let n_dec = sample_gaussian(&mut rng) * sigma_rad;
        obs_list.push(make_observation(
            "SMC_TEST",
            t,
            ra + n_ra,
            dec + n_dec,
            sigma_arcsec,
        ));
        observers.push(obs_st);
    }
    let obs_set = ObservationSet::new("SMC_TEST", obs_list);

    // Reference LSQ fit to construct a realistic broad prior cloud (4x Fisher std, offset by 1.5 sigma).
    let ls_res = differential_correction(
        &true_state,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        &LeastSquaresConfig::default(),
    )
    .expect("reference DC");
    let l_fisher = ls_res.covariance.cholesky().expect("fisher chol");
    let x_map = ls_res.state.to_vec6();
    let prior_shift = l_fisher.mul_vec(Vec6([1.2, -0.8, 0.9, -1.0, 0.7, -0.6]));
    let prior_center = Vec6(std::array::from_fn(|i| x_map.0[i] + prior_shift.0[i]));

    let n_init = 240usize;
    let mut init_samples = Vec::with_capacity(n_init);
    for i in 0..n_init {
        let z = Vec6(std::array::from_fn(|_| sample_gaussian(&mut rng) * 4.0));
        let dx = l_fisher.mul_vec(z);
        let x = Vec6(std::array::from_fn(|d| prior_center.0[d] + dx.0[d]));
        let cart = CartesianElements::from_vec6(x, Frame::Equatorial);
        init_samples.push(SampleOrbit {
            orbit: Orbit::new(
                format!("init_{i}"),
                epoch0,
                OrbitalElements::Cartesian(cart),
            ),
            chi2: 0.0,
            weight: 1.0 / n_init as f64,
            rho1_au: 1.5,
            rho2_au: 1.5,
        });
    }
    let init_ensemble = OrbitEnsemble {
        designation: "SMC_TEST".to_string(),
        epoch: epoch0,
        samples: init_samples,
        best_chi2: 0.0,
        n_trials: n_init,
        acceptance_rate: 1.0,
    };

    let cfg = SmcConfig {
        n_particles: 240,
        ess_ratio: 0.75,
        mcmc_steps_per_stage: 5,
        max_stages: 48,
        seed: 2026,
    };
    let res = smc_orbit_inversion(
        &init_ensemble,
        &obs_set,
        &observers,
        &prop,
        Option::<&AnalyticalEphemeris>::None,
        &cfg,
    )
    .expect("smc_orbit_inversion");

    eprintln!(
        "[SMC] stages={}, log_evidence={:.3}, final_ess={:.1}, acc={:.3}, best_chi2={:.2}",
        res.n_stages,
        res.log_evidence,
        res.final_ess,
        res.ensemble.acceptance_rate,
        res.ensemble.best_chi2
    );
    assert!(
        res.log_evidence.is_finite() && res.log_evidence < 0.0,
        "log_evidence = {}",
        res.log_evidence
    );
    assert_eq!(res.betas.first(), Some(&0.0));
    assert!(
        (res.betas.last().copied().unwrap_or(0.0) - 1.0).abs() < 1e-12,
        "betas did not reach 1.0: {:?}",
        res.betas
    );
    assert!(
        res.n_stages >= 2,
        "expected multi-stage tempering, got {} stages",
        res.n_stages
    );
    for pair in res.betas.windows(2) {
        assert!(
            pair[1] > pair[0],
            "betas not strictly increasing: {:?}",
            res.betas
        );
    }
    assert!(
        res.final_ess > 0.5 * cfg.n_particles as f64,
        "final_ess = {} <= 0.5 * {}",
        res.final_ess,
        cfg.n_particles
    );

    // Check posterior mean recovers true orbit within 2 sigma across all 6 coordinates.
    let states: Vec<Vec6> = res
        .ensemble
        .samples
        .iter()
        .map(|s| {
            s.orbit
                .to_cartesian(Frame::Equatorial)
                .expect("cart")
                .to_vec6()
        })
        .collect();
    let nf = states.len() as f64;
    let true_vec = true_state.to_vec6();
    for d in 0..6 {
        let mean = states.iter().map(|v| v.0[d]).sum::<f64>() / nf;
        let var = states
            .iter()
            .map(|v| {
                let diff = v.0[d] - mean;
                diff * diff
            })
            .sum::<f64>()
            / (nf - 1.0);
        let std = var.sqrt();
        assert!(std > 0.0 && std.is_finite());
        let z_err = (mean - true_vec.0[d]).abs() / std;
        assert!(
            z_err < 2.0,
            "SMC coord {d}: |mean - truth| / std = {z_err:.3} (>= 2.0)"
        );
    }
}

// ---------------------------------------------------------------------------
// Test 4: Preconditioned Hamiltonian Monte Carlo (HMC)
// ---------------------------------------------------------------------------

#[test]
fn test_hmc_orbit_sampler_posterior_and_fisher() {
    let ephem = AnalyticalEphemeris::new();
    let prop = UniversalTwoBody::new(GM_SUN);
    let mut rng = ChaCha8Rng::seed_from_u64(9001);

    let epoch0 = Epoch::from_calendar(2027, 8, 10.0, TimeScale::Tt).expect("epoch");
    let true_kep = KeplerianElements {
        a: 2.55,
        e: 0.09,
        i: 6.0 * DEG_TO_RAD,
        omega_node: 110.0 * DEG_TO_RAD,
        arg_peri: 210.0 * DEG_TO_RAD,
        mean_anom: 45.0 * DEG_TO_RAD,
    };
    let true_state = keplerian_to_equatorial(true_kep, epoch0);

    // 16 observations spanning 30 days with 0.2" Gaussian noise.
    let sigma_arcsec = 0.2;
    let sigma_rad = sigma_arcsec * ARCSEC_TO_RAD;
    let mut obs_list = Vec::new();
    let mut observers = Vec::new();
    for k in 0..16 {
        let t = epoch0.add_days(k as f64 * 2.0);
        let obs_st = earth_observer_at(&ephem, t);
        let (ra, dec, _) =
            predict_sky_with_range(&true_state, epoch0, t, &obs_st, &prop, true).expect("sky");
        let n_ra = sample_gaussian(&mut rng) * sigma_rad / dec.cos().abs().max(0.1);
        let n_dec = sample_gaussian(&mut rng) * sigma_rad;
        obs_list.push(make_observation(
            "HMC_TEST",
            t,
            ra + n_ra,
            dec + n_dec,
            sigma_arcsec,
        ));
        observers.push(obs_st);
    }
    let obs_set = ObservationSet::new("HMC_TEST", obs_list);

    let ls_res = differential_correction(
        &true_state,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        &LeastSquaresConfig::default(),
    )
    .expect("DC for HMC preconditioning");

    let cfg = HmcConfig {
        n_samples: 600,
        n_warmup: 150,
        n_leapfrog: 8,
        step_size: 0.25,
        target_accept: 0.65,
        seed: 777,
    };

    let res = hmc_orbit_sampler(
        &ls_res.state,
        &ls_res.covariance,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        Option::<&AnalyticalEphemeris>::None,
        &cfg,
    )
    .expect("hmc_orbit_sampler");

    eprintln!(
        "[HMC] acc={:.3}, adapted_eps={:.4}, ess_min={:.1}, best_chi2={:.2}",
        res.acceptance_rate, res.adapted_step_size, res.ess_min, res.ensemble.best_chi2
    );
    assert!(
        (0.45..=0.90).contains(&res.acceptance_rate),
        "HMC acceptance_rate = {:.3} outside [0.45, 0.90]",
        res.acceptance_rate
    );
    assert!(res.adapted_step_size.is_finite() && res.adapted_step_size > 0.0);
    assert!(
        res.ess_min > 50.0,
        "HMC ess_min = {:.1} too low",
        res.ess_min
    );
    assert_eq!(res.ensemble.samples.len(), cfg.n_samples);

    let states: Vec<Vec6> = res
        .ensemble
        .samples
        .iter()
        .map(|s| {
            s.orbit
                .to_cartesian(Frame::Equatorial)
                .expect("cart")
                .to_vec6()
        })
        .collect();
    let nf = states.len() as f64;
    let true_vec = true_state.to_vec6();
    let map_vec = ls_res.state.to_vec6();

    for d in 0..6 {
        let mean = states.iter().map(|v| v.0[d]).sum::<f64>() / nf;
        let var = states
            .iter()
            .map(|v| {
                let diff = v.0[d] - mean;
                diff * diff
            })
            .sum::<f64>()
            / (nf - 1.0);
        let hmc_std = var.sqrt();
        let fisher_std = ls_res.covariance.0[d][d].sqrt();

        // Posterior mean matches MAP tightly and recovers truth within 2.5 Fisher sigma.
        let map_z = (mean - map_vec.0[d]).abs() / fisher_std;
        assert!(
            map_z < 0.35,
            "HMC coord {d}: |mean - MAP| / fisher_std = {map_z:.3}"
        );
        let truth_z = (mean - true_vec.0[d]).abs() / fisher_std;
        assert!(
            truth_z < 2.5,
            "HMC coord {d}: |mean - truth| / fisher_std = {truth_z:.3}"
        );

        // Posterior std agrees with Fisher std within 25%.
        let rel_std_err = (hmc_std - fisher_std).abs() / fisher_std;
        assert!(
            rel_std_err < 0.25,
            "HMC coord {d}: hmc_std={hmc_std:.4e} vs fisher_std={fisher_std:.4e} (rel err {:.1}%)",
            100.0 * rel_std_err
        );
    }
}

// ---------------------------------------------------------------------------
// Test 5: Determinism & graceful error validation
// ---------------------------------------------------------------------------

#[test]
fn test_determinism_and_error_paths() {
    let ephem = AnalyticalEphemeris::new();
    let prop = UniversalTwoBody::new(GM_SUN);
    let epoch0 = Epoch::from_calendar(2027, 5, 1.0, TimeScale::Tt).expect("epoch");
    let state = keplerian_to_equatorial(
        KeplerianElements {
            a: 2.2,
            e: 0.1,
            i: 5.0 * DEG_TO_RAD,
            omega_node: 40.0 * DEG_TO_RAD,
            arg_peri: 100.0 * DEG_TO_RAD,
            mean_anom: 20.0 * DEG_TO_RAD,
        },
        epoch0,
    );

    let mut obs_list = Vec::new();
    let mut observers = Vec::new();
    for k in 0..8 {
        let t = epoch0.add_days(k as f64 * 2.5);
        let st = earth_observer_at(&ephem, t);
        let (ra, dec, _) =
            predict_sky_with_range(&state, epoch0, t, &st, &prop, true).expect("sky");
        obs_list.push(make_observation("DET", t, ra, dec, 0.2));
        observers.push(st);
    }
    let obs_set = ObservationSet::new("DET", obs_list);
    let ls = differential_correction(
        &state,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        &LeastSquaresConfig::default(),
    )
    .expect("lsq");

    // HMC bit-for-bit determinism for identical seed.
    let hcfg = HmcConfig {
        n_samples: 40,
        n_warmup: 20,
        n_leapfrog: 5,
        step_size: 0.2,
        target_accept: 0.65,
        seed: 12345,
    };
    let h1 = hmc_orbit_sampler(
        &ls.state,
        &ls.covariance,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        Option::<&AnalyticalEphemeris>::None,
        &hcfg,
    )
    .expect("h1");
    let h2 = hmc_orbit_sampler(
        &ls.state,
        &ls.covariance,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        Option::<&AnalyticalEphemeris>::None,
        &hcfg,
    )
    .expect("h2");
    assert_eq!(h1, h2);

    // Invalid configurations return Err cleanly without panicking.
    assert!(build_tracklet(0, &obs_set, &observers[..1]).is_err());
    assert!(heliolinc_link_tracklets(
        &[],
        &[observers.clone()],
        &HelioLinCConfig::with_ref_epoch(epoch0)
    )
    .is_err());
    assert!(hmc_orbit_sampler(
        &ls.state,
        &ls.covariance,
        epoch0,
        &obs_set,
        &observers,
        &prop,
        Option::<&AnalyticalEphemeris>::None,
        &HmcConfig {
            n_samples: 0,
            ..hcfg
        }
    )
    .is_err());
    assert!(smc_orbit_inversion(
        &h1.ensemble,
        &obs_set,
        &observers,
        &prop,
        Option::<&AnalyticalEphemeris>::None,
        &SmcConfig {
            n_particles: 1,
            ..SmcConfig::default()
        }
    )
    .is_err());
}
