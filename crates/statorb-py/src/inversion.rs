//! GIL-releasing, Rayon-parallel orbit inversion and linking bindings:
//! Lambert BVP, Levenberg-Marquardt differential correction, Statistical Ranging,
//! Volume of Variation, Covariance Sampling, Virtual Observation MCMC,
//! Observation Sampling, Adaptive MCMC Asteroid Mass Estimation,
//! Nelder-Mead Simplex, Ephemeris & Orbit Linking.

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use statorb_core::constants::{GM_SUN, INV_C_DAY_AU};
use statorb_core::{
    CartesianElements, Epoch, Frame, MatN, Orbit, OrbitalElements, StatOrbError, TimeScale, Vec3,
    Vec6,
};
use statorb_dynamics::Propagator;
use statorb_ephem::ObserverState;
use statorb_inversion::linking::{
    ephemeris_link_pair, orbit_link_pair, EphemerisLinkingConfig, OrbitLinkingConfig,
};
use statorb_inversion::lsq::{differential_correction as core_diff_corr, LeastSquaresConfig};
use statorb_inversion::mass::{
    run_mass_mcmc, AdaptationFlavor, CloseEncounterLikelihood, MassMcmcConfig, MassUnit,
    PerturberSpec, TestAsteroidDataset,
};
use statorb_inversion::ranging::{
    statistical_ranging as core_ranging, PriorConfig, RangingConfig, RangingMethod,
};
use statorb_inversion::twopoint::{solve_lambert_continued_fraction, solve_lambert_izzo};
use statorb_inversion::variation::{
    covariance_sampling as core_cov_sampling, observation_sampling as core_obs_sampling,
    simplex_optimize as core_simplex, virtual_observation_mcmc as core_vomcmc,
    volume_of_variation as core_vov, CovarianceSamplingConfig, CovarianceSamplingMode,
    ObservationSamplingConfig, ObservationSamplingMode, SimplexConfig, VomcmcConfig, VovConfig,
    VovMode,
};
use statorb_inversion::{OrbitEnsemble, SampleOrbit};
use statorb_io::ObservationSet;

use crate::io_bind::pydict_to_obs_set;
use crate::{
    build_observers_for_obs_set, extract_f64_vec_or_scalar, extract_mat6, extract_nx6,
    extract_vec3, extract_vec6, mat6_to_pyarray, parse_dyn_model, parse_frame, parse_integrator,
    resolve_context, to_py_err, with_propagator, EphemerisContext, IntegratorKind,
};

/// Convert an `OrbitEnsemble` into a Python dict with Cartesian Ecliptic & Keplerian arrays.
fn ensemble_to_pydict<'py>(py: Python<'py>, ens: &OrbitEnsemble) -> PyResult<Bound<'py, PyDict>> {
    let k = ens.samples.len();
    let mut flat_cart = Vec::with_capacity(k * 6);
    let mut flat_kep = Vec::with_capacity(k * 6);
    let mut chi2 = Vec::with_capacity(k);
    let mut weights = Vec::with_capacity(k);
    let mut rho1 = Vec::with_capacity(k);
    let mut rho2 = Vec::with_capacity(k);

    for s in &ens.samples {
        let cart_ecl = s.orbit.to_cartesian(Frame::Ecliptic).map_err(to_py_err)?;
        flat_cart.extend_from_slice(&cart_ecl.to_vec6().0);
        match s.orbit.to_keplerian() {
            Ok(kep) => flat_kep.extend_from_slice(&kep.to_vec6().0),
            Err(_) => flat_kep.extend_from_slice(&[f64::NAN; 6]),
        }
        chi2.push(s.chi2);
        weights.push(s.weight);
        rho1.push(s.rho1_au);
        rho2.push(s.rho2_au);
    }

    let states_arr = Array2::from_shape_vec((k, 6), flat_cart)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    let kep_arr = Array2::from_shape_vec((k, 6), flat_kep)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let dict = PyDict::new(py);
    dict.set_item("designation", &ens.designation)?;
    dict.set_item("frame", "ecliptic")?;
    dict.set_item("states", states_arr)?;
    dict.set_item("keplerian", kep_arr)?;
    dict.set_item("chi2", chi2.into_pyarray(py))?;
    dict.set_item("weights", weights.into_pyarray(py))?;
    dict.set_item("rho1_au", rho1.into_pyarray(py))?;
    dict.set_item("rho2_au", rho2.into_pyarray(py))?;
    dict.set_item("epoch_mjd_tt", ens.epoch.mjd_tt())?;
    dict.set_item("best_chi2", ens.best_chi2)?;
    dict.set_item("n_trials", ens.n_trials)?;
    dict.set_item("acceptance_rate", ens.acceptance_rate)?;
    Ok(dict)
}

/// Reconstruct a Rust `OrbitEnsemble` from a Python `ensemble_dict`.
fn pydict_to_ensemble(obj: &Bound<'_, PyAny>) -> PyResult<OrbitEnsemble> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("ensemble_dict must be a Python dict"))?;

    let states_obj = dict
        .get_item("states")?
        .ok_or_else(|| PyValueError::new_err("ensemble_dict missing 'states'"))?;
    let states_arr: PyReadonlyArray2<'_, f64> = states_obj
        .extract()
        .map_err(|_| PyValueError::new_err("ensemble_dict['states'] must be a 2D float64 array"))?;
    let rows = extract_nx6(states_arr, "states")?;
    let k = rows.len();

    let epoch_mjd_tt: f64 = dict
        .get_item("epoch_mjd_tt")?
        .ok_or_else(|| PyValueError::new_err("ensemble_dict missing 'epoch_mjd_tt'"))?
        .extract()?;
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);

    let frame = match dict.get_item("frame")? {
        Some(v) if !v.is_none() => parse_frame(&v.extract::<String>()?)?,
        _ => Frame::Ecliptic,
    };

    let designation: String = match dict.get_item("designation")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => String::new(),
    };

    let extract_vec = |key: &str, default: f64| -> PyResult<Vec<f64>> {
        match dict.get_item(key)? {
            None => Ok(vec![default; k]),
            Some(val) if val.is_none() => Ok(vec![default; k]),
            Some(val) => {
                if let Ok(arr) = val.extract::<PyReadonlyArray1<'_, f64>>() {
                    return Ok(arr.as_array().iter().copied().collect());
                }
                val.extract::<Vec<f64>>().map_err(|_| {
                    PyValueError::new_err(format!("ensemble_dict['{key}'] must be 1D float"))
                })
            }
        }
    };

    let weights = extract_vec("weights", if k > 0 { 1.0 / k as f64 } else { 0.0 })?;
    let chi2s = extract_vec("chi2", 0.0)?;
    let rho1s = extract_vec("rho1_au", 0.0)?;
    let rho2s = extract_vec("rho2_au", 0.0)?;

    if weights.len() != k || chi2s.len() != k || rho1s.len() != k || rho2s.len() != k {
        return Err(PyValueError::new_err(
            "ensemble_dict arrays must all have length K matching states.shape[0]",
        ));
    }

    let best_chi2: f64 = match dict.get_item("best_chi2")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => chi2s.iter().copied().fold(f64::INFINITY, f64::min),
    };
    let n_trials: usize = match dict.get_item("n_trials")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => k,
    };
    let acceptance_rate: f64 = match dict.get_item("acceptance_rate")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 1.0,
    };

    let mut samples = Vec::with_capacity(k);
    for i in 0..k {
        let st = CartesianElements::from_vec6(Vec6(rows[i]), frame);
        let orb = Orbit::new(designation.clone(), epoch, OrbitalElements::Cartesian(st));
        samples.push(SampleOrbit {
            orbit: orb,
            chi2: chi2s[i],
            weight: weights[i],
            rho1_au: rho1s[i],
            rho2_au: rho2s[i],
        });
    }

    Ok(OrbitEnsemble {
        designation,
        epoch,
        samples,
        best_chi2,
        n_trials,
        acceptance_rate,
    })
}

type LambertBranchPair<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// Solve Lambert's two-point BVP using Izzo (2015), returning `list[(v1, v2)]` in AU/day.
#[pyfunction]
#[pyo3(signature = (r1, r2, dt_days, prograde=true, multi_rev=0))]
pub(crate) fn solve_lambert<'py>(
    py: Python<'py>,
    r1: &Bound<'_, PyAny>,
    r2: &Bound<'_, PyAny>,
    dt_days: f64,
    prograde: bool,
    multi_rev: u32,
) -> PyResult<Vec<LambertBranchPair<'py>>> {
    let r1_v = extract_vec3(r1, "r1")?;
    let r2_v = extract_vec3(r2, "r2")?;
    let sols =
        solve_lambert_izzo(r1_v, r2_v, dt_days, GM_SUN, prograde, multi_rev).map_err(to_py_err)?;
    Ok(sols
        .into_iter()
        .map(|(v1, v2)| {
            (
                v1.0.to_vec().into_pyarray(py),
                v2.0.to_vec().into_pyarray(py),
            )
        })
        .collect())
}

/// Correlated Levenberg-Marquardt differential correction (LSL) with optional outlier rejection.
#[pyfunction]
#[pyo3(signature = (
    initial_state_6,
    epoch_mjd_tt,
    obs_dict,
    dyn_model="N",
    integrator="ias15",
    frame="equatorial",
    outlier_rejection=true,
    outlier_sigma=4.0,
    max_iterations=50,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn differential_correction<'py>(
    py: Python<'py>,
    initial_state_6: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    obs_dict: &Bound<'_, PyAny>,
    dyn_model: &str,
    integrator: &str,
    frame: &str,
    outlier_rejection: bool,
    outlier_sigma: f64,
    max_iterations: usize,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let state_arr = extract_vec6(initial_state_6, "initial_state_6")?;
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);
    let init_state = CartesianElements::from_vec6(Vec6(state_arr), fr);

    let cfg = LeastSquaresConfig {
        max_iterations,
        outlier_rejection,
        outlier_sigma,
        ..LeastSquaresConfig::default()
    };

    let res = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                int_kind,
                true,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| core_diff_corr(&init_state, epoch, &obs_set, &observers, prop, &cfg),
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("state", res.state.to_vec6().0.to_vec().into_pyarray(py))?;
    dict.set_item("epoch_mjd_tt", res.epoch.mjd_tt())?;
    dict.set_item("covariance", mat6_to_pyarray(py, res.covariance))?;
    dict.set_item("chi2", res.chi2)?;
    dict.set_item("reduced_chi2", res.reduced_chi2)?;
    dict.set_item("rms_arcsec", res.rms_arcsec)?;
    dict.set_item(
        "residuals_ra_arcsec",
        res.residuals_ra_arcsec.into_pyarray(py),
    )?;
    dict.set_item(
        "residuals_dec_arcsec",
        res.residuals_dec_arcsec.into_pyarray(py),
    )?;
    dict.set_item("active_mask", res.active_mask.into_pyarray(py))?;
    dict.set_item("iterations", res.iterations)?;
    dict.set_item("converged", res.converged)?;
    Ok(dict)
}

fn parse_ranging_method(s: &str) -> PyResult<RangingMethod> {
    match s.trim().to_ascii_lowercase().as_str() {
        "mc" | "monte_carlo" | "monte-carlo" | "montecarlo" => Ok(RangingMethod::MonteCarlo),
        "automatic" | "auto" => Ok(RangingMethod::Automatic),
        "stepwise" | "stepwise_mc" | "stepwise-mc" => Ok(RangingMethod::Stepwise),
        "mcmc" => Ok(RangingMethod::Mcmc),
        "random_walk" | "random-walk" | "randomwalk" | "rw" => Ok(RangingMethod::RandomWalk),
        _ => Err(PyValueError::new_err(format!(
            "unknown ranging method '{s}' (expected mc, automatic, stepwise, mcmc, or random_walk)"
        ))),
    }
}

/// Parallel Statistical Orbital Ranging (MC, Automatic, Stepwise, MCMC, Random-Walk).
#[pyfunction]
#[pyo3(signature = (
    obs_dict,
    target_epoch_mjd_tt=None,
    method="automatic",
    n_samples=2000,
    max_trials=100000,
    n_iterations=3,
    rho1_min=0.05,
    rho1_max=100.0,
    dchi2_max=30.0,
    use_jeffreys_prior=false,
    dyn_model="2",
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn statistical_ranging<'py>(
    py: Python<'py>,
    obs_dict: &Bound<'_, PyAny>,
    target_epoch_mjd_tt: Option<f64>,
    method: &str,
    n_samples: usize,
    max_trials: usize,
    n_iterations: usize,
    rho1_min: f64,
    rho1_max: f64,
    dchi2_max: f64,
    use_jeffreys_prior: bool,
    dyn_model: &str,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let rmethod = parse_ranging_method(method)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);

    let target_ep = resolve_target_epoch(&obs_set, target_epoch_mjd_tt)?;

    let cfg = RangingConfig {
        method: rmethod,
        n_samples,
        max_trials,
        n_iterations,
        rho1_bounds: (rho1_min, rho1_max),
        dchi2_max,
        seed,
        prior: PriorConfig {
            use_jeffreys_prior,
            ..PriorConfig::default()
        },
        ..RangingConfig::default()
    };

    // Note: ranging.rs constructs trial Cartesian states in Frame::Equatorial.
    let ens = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                Frame::Equatorial,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| core_ranging(&obs_set, &observers, target_ep, prop, &cfg),
            )
        })
        .map_err(to_py_err)?;

    ensemble_to_pydict(py, &ens)
}

/// Volume of Variation (Muinonen et al. 2006) along principal covariance axes (GIL released).
#[pyfunction]
#[pyo3(signature = (
    nominal_state_6,
    covariance_6x6,
    epoch_mjd_tt,
    obs_dict,
    n_points=51,
    dchi2_max=9.0,
    auto_scale=true,
    dyn_model="2",
    ctx=None,
    mode="lov",
    frame="equatorial",
    seed=42
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn volume_of_variation<'py>(
    py: Python<'py>,
    nominal_state_6: &Bound<'_, PyAny>,
    covariance_6x6: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    obs_dict: &Bound<'_, PyAny>,
    n_points: usize,
    dchi2_max: f64,
    auto_scale: bool,
    dyn_model: &str,
    ctx: Option<&EphemerisContext>,
    mode: &str,
    frame: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let nom_arr = extract_vec6(nominal_state_6, "nominal_state_6")?;
    let cov = extract_mat6(covariance_6x6, "covariance_6x6")?;
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);
    let nominal = CartesianElements::from_vec6(Vec6(nom_arr), fr);

    let vov_mode = match mode.trim().to_ascii_lowercase().as_str() {
        "lov" | "1d" | "line" => VovMode::LineOfVariation { n_points },
        "full" | "full6d" | "6d" | "vov" => VovMode::Full6D {
            n_samples: n_points,
        },
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown vov mode '{mode}' (expected 'lov' or 'full6d')"
            )))
        }
    };

    let cfg = VovConfig {
        mode: vov_mode,
        delta_chi2_max: dchi2_max,
        auto_scale,
        seed: Some(seed),
        ..VovConfig::default()
    };

    let res = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| core_vov(&nominal, epoch, &cov, &obs_set, &observers, prop, &cfg),
            )
        })
        .map_err(to_py_err)?;

    let dict = ensemble_to_pydict(py, &res.ensemble)?;
    dict.set_item(
        "pos_bounds_sigma",
        res.pos_bounds_sigma.to_vec().into_pyarray(py),
    )?;
    dict.set_item(
        "neg_bounds_sigma",
        res.neg_bounds_sigma.to_vec().into_pyarray(py),
    )?;
    dict.set_item("chi2_nominal", res.chi2_nominal)?;
    Ok(dict)
}

/// Covariance sampling (Gaussian or uniform k-sigma ellipsoid) with exact nonlinear importance weights.
#[pyfunction]
#[pyo3(signature = (
    nominal_state_6,
    covariance_6x6,
    epoch_mjd_tt,
    obs_dict,
    n_samples=500,
    mode="gaussian",
    dyn_model="2",
    seed=42,
    ctx=None,
    frame="equatorial"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn covariance_sampling<'py>(
    py: Python<'py>,
    nominal_state_6: &Bound<'_, PyAny>,
    covariance_6x6: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    obs_dict: &Bound<'_, PyAny>,
    n_samples: usize,
    mode: &str,
    dyn_model: &str,
    seed: u64,
    ctx: Option<&EphemerisContext>,
    frame: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let nom_arr = extract_vec6(nominal_state_6, "nominal_state_6")?;
    let cov = extract_mat6(covariance_6x6, "covariance_6x6")?;
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);
    let nominal = CartesianElements::from_vec6(Vec6(nom_arr), fr);

    let cov_mode = match mode.trim().to_ascii_lowercase().as_str() {
        "gaussian" | "normal" => CovarianceSamplingMode::Gaussian { scale: 1.0 },
        "uniform" | "ellipsoid" | "uniform_ellipsoid" | "uniform-ellipsoid" => {
            CovarianceSamplingMode::UniformEllipsoid { k_sigma: 3.0 }
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown covariance_sampling mode '{mode}' (expected 'gaussian' or 'uniform')"
            )))
        }
    };

    let cfg = CovarianceSamplingConfig {
        n_samples,
        mode: cov_mode,
        max_delta_chi2: None,
        seed: Some(seed),
    };

    let ens = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| core_cov_sampling(&nominal, epoch, &cov, &obs_set, &observers, prop, &cfg),
            )
        })
        .map_err(to_py_err)?;

    ensemble_to_pydict(py, &ens)
}

/// Derivative-free 6D Nelder-Mead simplex optimizer minimizing astrometric chi-squared.
#[pyfunction]
#[pyo3(signature = (
    initial_state_6,
    epoch_mjd_tt,
    obs_dict,
    dyn_model="2",
    max_evals=1000,
    ctx=None,
    frame="equatorial"
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn simplex_optimize<'py>(
    py: Python<'py>,
    initial_state_6: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    obs_dict: &Bound<'_, PyAny>,
    dyn_model: &str,
    max_evals: usize,
    ctx: Option<&EphemerisContext>,
    frame: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let init_arr = extract_vec6(initial_state_6, "initial_state_6")?;
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);
    let initial = CartesianElements::from_vec6(Vec6(init_arr), fr);

    let cfg = SimplexConfig {
        max_iterations: max_evals,
        ..SimplexConfig::default()
    };

    let res = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| core_simplex(&initial, epoch, &obs_set, &observers, prop, &cfg),
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("state", res.state.to_vec6().0.to_vec().into_pyarray(py))?;
    dict.set_item("epoch_mjd_tt", res.epoch.mjd_tt())?;
    dict.set_item("chi2", res.chi2)?;
    dict.set_item("reduced_chi2", res.reduced_chi2)?;
    dict.set_item("rms_arcsec", res.rms_arcsec)?;
    dict.set_item("iterations", res.iterations)?;
    dict.set_item("evaluations", res.evaluations)?;
    dict.set_item("converged", res.converged)?;
    Ok(dict)
}

/// Intra-apparition ephemeris linking between an orbit ensemble and a second observation tracklet.
#[pyfunction]
#[pyo3(signature = (ensemble_dict, tracklet_obs_dict, dyn_model="2", ctx=None))]
pub(crate) fn ephemeris_linking<'py>(
    py: Python<'py>,
    ensemble_dict: &Bound<'_, PyAny>,
    tracklet_obs_dict: &Bound<'_, PyAny>,
    dyn_model: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let ens = pydict_to_ensemble(ensemble_dict)?;
    let obs_set = pydict_to_obs_set(tracklet_obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let cfg = EphemerisLinkingConfig::default();

    // Note: ephemeris_link_pair converts samples to Frame::Ecliptic before propagation.
    let cand = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                Frame::Ecliptic,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| ephemeris_link_pair(&ens, 0, &obs_set, &observers, 0, prop, &cfg),
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("match_score", cand.match_score)?;
    dict.set_item("overlap_fraction", cand.overlap_fraction)?;
    dict.set_item("weighted_overlap", cand.weighted_overlap)?;
    dict.set_item("min_chi2", cand.min_chi2)?;
    dict.set_item("min_reduced_chi2", cand.min_reduced_chi2)?;
    dict.set_item("mean_mahalanobis", cand.mahalanobis_distance)?;
    dict.set_item("log_evidence", cand.log_evidence)?;
    dict.set_item("best_angular_sep_arcsec", cand.best_angular_sep_arcsec)?;
    dict.set_item(
        "centroid_angular_sep_arcsec",
        cand.centroid_angular_sep_arcsec,
    )?;
    Ok(dict)
}

/// Inter-apparition orbit linking between two orbit ensembles (Mahalanobis, Bhattacharyya, 6D KDE).
#[pyfunction]
#[pyo3(signature = (ensemble_a_dict, ensemble_b_dict, dyn_model="2", ctx=None))]
pub(crate) fn orbit_linking<'py>(
    py: Python<'py>,
    ensemble_a_dict: &Bound<'_, PyAny>,
    ensemble_b_dict: &Bound<'_, PyAny>,
    dyn_model: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let ens_a = pydict_to_ensemble(ensemble_a_dict)?;
    let ens_b = pydict_to_ensemble(ensemble_b_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let (ephem, _cat, ast_spk) = resolve_context(ctx);
    let cfg = OrbitLinkingConfig::default();

    let cand = py
        .detach(|| {
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                Frame::Ecliptic,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| orbit_link_pair(&ens_a, 0, &ens_b, 0, Some(prop), &cfg),
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("mahalanobis_distance", cand.mahalanobis_distance)?;
    dict.set_item("bhattacharyya_distance", cand.bhattacharyya_distance)?;
    dict.set_item("bhattacharyya_coeff", cand.bhattacharyya_coeff)?;
    dict.set_item("kde_overlap", cand.kde_overlap_normalized)?;
    dict.set_item("kde_overlap_integral", cand.kde_overlap_integral)?;
    dict.set_item("log_kde_overlap", cand.log_kde_overlap)?;
    dict.set_item("match_score", cand.match_score)?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// Virtual Observation MCMC, Observation Sampling & Asteroid Mass Estimation
// ---------------------------------------------------------------------------

fn resolve_target_epoch(
    obs_set: &ObservationSet,
    target_epoch_mjd_tt: Option<f64>,
) -> PyResult<Epoch> {
    match target_epoch_mjd_tt {
        Some(mjd) => Ok(Epoch::from_mjd(mjd, TimeScale::Tt)),
        None => {
            let active_mjds: Vec<f64> = obs_set
                .observations
                .iter()
                .filter(|o| o.active)
                .map(|o| o.epoch.mjd_tt())
                .collect();
            if active_mjds.is_empty() {
                return Err(PyValueError::new_err("obs_dict has no active observations"));
            }
            let mid = 0.5 * (active_mjds[0] + active_mjds[active_mjds.len() - 1]);
            Ok(Epoch::from_mjd(mid, TimeScale::Tt))
        }
    }
}

/// Construct an initial Equatorial `CartesianElements` at `target_epoch` from the first and last
/// active observations and initial topocentric range guesses `(rho1_init, rho2_init)` via Lambert BVP.
fn nominal_from_init_ranges(
    obs_set: &ObservationSet,
    observers: &[ObserverState],
    rho1_init: f64,
    rho2_init: f64,
    target_epoch: Epoch,
    prop: &dyn Propagator,
) -> statorb_core::Result<CartesianElements> {
    let active_indices: Vec<usize> = obs_set
        .observations
        .iter()
        .enumerate()
        .filter_map(|(i, o)| if o.active { Some(i) } else { None })
        .collect();
    if active_indices.len() < 2 {
        return Err(StatOrbError::InsufficientData(
            "at least 2 active observations are required".into(),
        ));
    }
    let i1 = active_indices[0];
    let i2 = active_indices[active_indices.len() - 1];
    let obs1 = &obs_set.observations[i1];
    let obs2 = &obs_set.observations[i2];
    let observer1 = &observers[i1];
    let observer2 = &observers[i2];

    let unit_vec = |ra: f64, dec: f64| -> Vec3 {
        let (sd, cd) = dec.sin_cos();
        let (sa, ca) = ra.sin_cos();
        Vec3::new(cd * ca, cd * sa, sd)
    };

    let obs1_eq = Frame::rotate_vec3(observer1.pos_helio, observer1.frame, Frame::Equatorial);
    let obs2_eq = Frame::rotate_vec3(observer2.pos_helio, observer2.frame, Frame::Equatorial);
    let sun1_eq = Frame::rotate_vec3(observer1.sun_bary_vel, observer1.frame, Frame::Equatorial);
    let sun2_eq = Frame::rotate_vec3(observer2.sun_bary_vel, observer2.frame, Frame::Equatorial);
    let lt1 = rho1_init * INV_C_DAY_AU;
    let lt2 = rho2_init * INV_C_DAY_AU;
    let r1 = obs1_eq + unit_vec(obs1.ra_rad, obs1.dec_rad) * rho1_init + sun1_eq * lt1;
    let r2 = obs2_eq + unit_vec(obs2.ra_rad, obs2.dec_rad) * rho2_init + sun2_eq * lt2;

    let t1_emit = observer1.epoch.add_days(-lt1);
    let t2_emit = observer2.epoch.add_days(-lt2);
    let dt = t2_emit.sub_days(t1_emit);
    if dt <= 1e-9 {
        return Err(StatOrbError::InvalidArgument(
            "reference observations must have distinct increasing epochs".into(),
        ));
    }

    let (v1, _v2) = match solve_lambert_continued_fraction(r1, r2, dt, GM_SUN) {
        Ok(v) => v,
        Err(_) => {
            let prograde = r1.cross(r2).z() >= 0.0;
            let sols = solve_lambert_izzo(r1, r2, dt, GM_SUN, prograde, 0)?;
            sols[0]
        }
    };

    let st_t1 = CartesianElements::new(r1, v1, Frame::Equatorial);
    if (target_epoch.sub_days(t1_emit)).abs() < 1e-14 {
        Ok(st_t1)
    } else {
        prop.propagate_state(&st_t1, t1_emit, target_epoch)
    }
}

/// Virtual Observation MCMC (Muinonen et al. 2012) mapping non-Gaussian short-arc posteriors.
#[pyfunction]
#[pyo3(signature = (
    obs_dict,
    target_epoch_mjd_tt=None,
    n_samples=500,
    burn_in=200,
    thin=2,
    rho1_init=2.0,
    rho2_init=2.0,
    dyn_model="2",
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn virtual_observation_mcmc<'py>(
    py: Python<'py>,
    obs_dict: &Bound<'_, PyAny>,
    target_epoch_mjd_tt: Option<f64>,
    n_samples: usize,
    burn_in: usize,
    thin: usize,
    rho1_init: f64,
    rho2_init: f64,
    dyn_model: &str,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    if !rho1_init.is_finite() || rho1_init <= 0.0 || !rho2_init.is_finite() || rho2_init <= 0.0 {
        return Err(PyValueError::new_err(
            "rho1_init and rho2_init must be finite and strictly positive",
        ));
    }
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let target_ep = resolve_target_epoch(&obs_set, target_epoch_mjd_tt)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);

    let cfg = VomcmcConfig {
        n_samples,
        burn_in,
        thin,
        max_rho_au: 200.0_f64.max(rho1_init.max(rho2_init) * 5.0),
        seed: Some(seed),
        ..VomcmcConfig::default()
    };

    let ens = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                Frame::Equatorial,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    let nominal = nominal_from_init_ranges(
                        &obs_set, &observers, rho1_init, rho2_init, target_ep, prop,
                    )?;
                    core_vomcmc(&nominal, target_ep, &obs_set, &observers, prop, &cfg)
                },
            )
        })
        .map_err(to_py_err)?;

    ensemble_to_pydict(py, &ens)
}

fn parse_obs_sampling_mode(s: &str) -> PyResult<ObservationSamplingMode> {
    match s.trim().to_ascii_lowercase().as_str() {
        "independence" | "independence_mh" | "independence-mh" | "indep" | "imh" => {
            Ok(ObservationSamplingMode::IndependenceMh)
        }
        "random_walk" | "random-walk" | "randomwalk" | "random_walk_mh" | "random-walk-mh"
        | "rw" | "rwmh" => Ok(ObservationSamplingMode::RandomWalkMh),
        _ => Err(PyValueError::new_err(format!(
            "unknown observation_sampling mode '{s}' (expected 'independence' or 'random_walk')"
        ))),
    }
}

/// Observation Sampling (Independence MH or Random-Walk MH) perturbing astrometry within error bars.
#[pyfunction]
#[pyo3(signature = (
    obs_dict,
    target_epoch_mjd_tt=None,
    mode="independence",
    n_samples=500,
    burn_in=100,
    rho1_init=2.0,
    rho2_init=2.0,
    dyn_model="2",
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn observation_sampling<'py>(
    py: Python<'py>,
    obs_dict: &Bound<'_, PyAny>,
    target_epoch_mjd_tt: Option<f64>,
    mode: &str,
    n_samples: usize,
    burn_in: usize,
    rho1_init: f64,
    rho2_init: f64,
    dyn_model: &str,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    if !rho1_init.is_finite() || rho1_init <= 0.0 || !rho2_init.is_finite() || rho2_init <= 0.0 {
        return Err(PyValueError::new_err(
            "rho1_init and rho2_init must be finite and strictly positive",
        ));
    }
    let obs_set = pydict_to_obs_set(obs_dict)?;
    let target_ep = resolve_target_epoch(&obs_set, target_epoch_mjd_tt)?;
    let obs_mode = parse_obs_sampling_mode(mode)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);

    let active_mjds: Vec<f64> = obs_set
        .observations
        .iter()
        .filter(|o| o.active)
        .map(|o| o.epoch.mjd_tt())
        .collect();
    let dt_arc = if active_mjds.len() >= 2 {
        (active_mjds[active_mjds.len() - 1] - active_mjds[0])
            .abs()
            .max(1.0)
    } else {
        1.0
    };
    let (obs_step_scale, range_rel_sigma) = match obs_mode {
        ObservationSamplingMode::IndependenceMh => (1.0, (0.025 / dt_arc).clamp(0.001, 0.015)),
        ObservationSamplingMode::RandomWalkMh => (0.5, (0.016 / dt_arc).clamp(0.0005, 0.01)),
    };

    let cfg = ObservationSamplingConfig {
        mode: obs_mode,
        n_samples,
        burn_in,
        obs_step_scale,
        range_rel_sigma,
        max_rho_au: 200.0_f64.max(rho1_init.max(rho2_init) * 5.0),
        seed: Some(seed),
        ..ObservationSamplingConfig::default()
    };

    let ens = py
        .detach(|| {
            let observers = build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
            with_propagator(
                dyn_kind,
                IntegratorKind::Ias15,
                true,
                Frame::Equatorial,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    let nominal = nominal_from_init_ranges(
                        &obs_set, &observers, rho1_init, rho2_init, target_ep, prop,
                    )?;
                    core_obs_sampling(&nominal, target_ep, &obs_set, &observers, prop, &cfg)
                },
            )
        })
        .map_err(to_py_err)?;

    ensemble_to_pydict(py, &ens)
}

fn extract_nx6_any(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<[f64; 6]>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        return extract_nx6(arr, name);
    }
    let rows: Vec<Vec<f64>> = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 2D array of shape (N, 6)")))?;
    let mut out = Vec::with_capacity(rows.len());
    for (idx, row) in rows.into_iter().enumerate() {
        if row.len() != 6 {
            return Err(PyValueError::new_err(format!(
                "{name}[{idx}] must have length 6, got {}",
                row.len()
            )));
        }
        out.push(std::array::from_fn(|j| row[j]));
    }
    Ok(out)
}

fn parse_adaptation_flavor(s: &str) -> PyResult<AdaptationFlavor> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "fixed" | "mh" => Ok(AdaptationFlavor::None),
        "am" => Ok(AdaptationFlavor::Am),
        "ram" => Ok(AdaptationFlavor::Ram),
        "aswam" => Ok(AdaptationFlavor::Aswam),
        "gaswam" => Ok(AdaptationFlavor::Gaswam),
        _ => Err(PyValueError::new_err(format!(
            "unknown adaptation flavor '{s}' (expected none, am, ram, aswam, or gaswam)"
        ))),
    }
}

fn parse_mass_unit(s: &str) -> PyResult<MassUnit> {
    match s.trim().to_ascii_lowercase().as_str() {
        "solar_masses_1e11" | "solar-masses-1e11" | "1e-11" | "1e11" | "msun_1e11" => {
            Ok(MassUnit::SolarMasses1e11)
        }
        "solar_masses" | "solar-masses" | "msun" | "m_sun" => Ok(MassUnit::SolarMasses),
        _ => Err(PyValueError::new_err(format!(
            "unknown mass_unit '{s}' (expected 'solar_masses_1e11' or 'solar_masses')"
        ))),
    }
}

/// Build a physically scaled diagonal initial proposal covariance for `[x_1..x_K, M_1..M_P]`.
fn build_initial_mass_cov(
    test_states: &[[f64; 6]],
    obs_sets: &[ObservationSet],
    masses_init: &[f64],
    mass_unit: MassUnit,
) -> MatN {
    let k_count = test_states.len();
    let p_count = masses_init.len();
    let dim = 6 * k_count + p_count;
    let mut cov = MatN::zeros(dim);

    for (k, (state, obs_set)) in test_states.iter().zip(obs_sets.iter()).enumerate() {
        let r_norm = (state[0] * state[0] + state[1] * state[1] + state[2] * state[2])
            .sqrt()
            .max(0.1);
        let active_obs: Vec<_> = obs_set.observations.iter().filter(|o| o.active).collect();
        let n_act = active_obs.len().max(1) as f64;
        let mean_sig = if active_obs.is_empty() {
            1e-6
        } else {
            active_obs
                .iter()
                .map(|o| 0.5 * (o.sigma_ra_rad + o.sigma_dec_rad))
                .sum::<f64>()
                / n_act
        };
        let (t_min, t_max) =
            active_obs
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| {
                    let mjd = o.epoch.mjd_tt();
                    (lo.min(mjd), hi.max(mjd))
                });
        let dt_arc = if t_min.is_finite() && t_max.is_finite() {
            (t_max - t_min).max(10.0)
        } else {
            100.0
        };

        let sigma_pos = (0.5 * r_norm * mean_sig / n_act.sqrt()).clamp(1e-8, 1e-4);
        let sigma_vel = (2.0 * sigma_pos / dt_arc).clamp(1e-10, 1e-6);
        let var_pos = sigma_pos * sigma_pos;
        let var_vel = sigma_vel * sigma_vel;

        let base = 6 * k;
        for i in 0..3 {
            cov.set(base + i, base + i, var_pos);
            cov.set(base + 3 + i, base + 3 + i, var_vel);
        }
    }

    let mass_floor = match mass_unit {
        MassUnit::SolarMasses1e11 => 0.5,
        MassUnit::SolarMasses => 5e-12,
    };
    for (j, &m0) in masses_init.iter().enumerate() {
        let sigma_m = (0.05 * m0.abs()).max(mass_floor);
        cov.set(6 * k_count + j, 6 * k_count + j, sigma_m * sigma_m);
    }

    cov
}

/// Multi-chain adaptive MCMC asteroid mass estimation (Siltala & Granvik 2017, 2020)
/// supporting GASWAM, RAM, ASWAM, AM, and fixed MH over close-encounter N-body astrometry.
#[pyfunction]
#[pyo3(signature = (
    test_states_kx6,
    perturber_states_px6,
    perturber_masses_init,
    epoch_mjd_tt,
    test_obs_dicts,
    flavor="gaswam",
    n_samples=2000,
    burn_in=500,
    thin=1,
    n_chains=2,
    lock_masses=false,
    mass_unit="solar_masses_1e11",
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn mass_estimation_mcmc<'py>(
    py: Python<'py>,
    test_states_kx6: &Bound<'_, PyAny>,
    perturber_states_px6: &Bound<'_, PyAny>,
    perturber_masses_init: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    test_obs_dicts: &Bound<'_, PyAny>,
    flavor: &str,
    n_samples: usize,
    burn_in: usize,
    thin: usize,
    n_chains: usize,
    lock_masses: bool,
    mass_unit: &str,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let test_states = extract_nx6_any(test_states_kx6, "test_states_kx6")?;
    let pert_states = extract_nx6_any(perturber_states_px6, "perturber_states_px6")?;
    let k_count = test_states.len();
    let p_count = pert_states.len();
    if k_count == 0 {
        return Err(PyValueError::new_err(
            "test_states_kx6 must contain at least one test asteroid",
        ));
    }
    if p_count == 0 {
        return Err(PyValueError::new_err(
            "perturber_states_px6 must contain at least one perturbing asteroid",
        ));
    }
    let masses_init =
        extract_f64_vec_or_scalar(perturber_masses_init, p_count, "perturber_masses_init")?;
    if n_samples == 0 || thin == 0 || n_chains == 0 {
        return Err(PyValueError::new_err(
            "n_samples, thin, and n_chains must be >= 1",
        ));
    }

    let obs_list: Vec<Bound<'_, PyAny>> = test_obs_dicts.extract().map_err(|_| {
        PyValueError::new_err("test_obs_dicts must be a sequence of obs_dict dicts")
    })?;
    if obs_list.len() != k_count {
        return Err(PyValueError::new_err(format!(
            "test_obs_dicts length ({}) must match test_states_kx6 rows ({k_count})",
            obs_list.len()
        )));
    }
    let mut obs_sets = Vec::with_capacity(k_count);
    for item in &obs_list {
        obs_sets.push(pydict_to_obs_set(item)?);
    }

    let adapt_flavor = parse_adaptation_flavor(flavor)?;
    let unit = parse_mass_unit(mass_unit)?;
    let (ephem, cat, _ast_spk) = resolve_context(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);

    let dim = 6 * k_count + p_count;
    let mut initial_theta = Vec::with_capacity(dim);
    for st in &test_states {
        initial_theta.extend_from_slice(st);
    }
    initial_theta.extend_from_slice(&masses_init);

    let initial_cov = build_initial_mass_cov(&test_states, &obs_sets, &masses_init, unit);

    let perturbers: Vec<PerturberSpec> = pert_states
        .iter()
        .enumerate()
        .map(|(j, st)| PerturberSpec {
            name: format!("perturber_{j}"),
            state: CartesianElements::from_vec6(Vec6(*st), Frame::Ecliptic),
        })
        .collect();

    let n_steps = burn_in.saturating_add(n_samples.saturating_mul(thin));
    let adapt_start = if burn_in > 0 {
        (burn_in / 5).clamp(20, 100).min(burn_in)
    } else {
        100
    };

    let cfg = MassMcmcConfig {
        flavor: adapt_flavor,
        n_chains,
        n_steps,
        burn_in,
        thin,
        adapt_start,
        lock_masses,
        initial_jitter_scale: 0.1,
        mass_unit: unit,
        seed: Some(seed),
        ..MassMcmcConfig::default()
    };

    let res = py
        .detach(|| {
            let mut datasets = Vec::with_capacity(k_count);
            for obs_set in obs_sets {
                let observers =
                    build_observers_for_obs_set(&obs_set, ephem.as_ref(), cat.as_ref())?;
                datasets.push(TestAsteroidDataset {
                    observations: obs_set,
                    observers,
                });
            }
            let likelihood =
                CloseEncounterLikelihood::new(epoch, Frame::Ecliptic, unit, perturbers, datasets)?;
            run_mass_mcmc(&likelihood, &initial_theta, &initial_cov, &cfg)
        })
        .map_err(to_py_err)?;

    let masses_median: Vec<f64> = res.mass_summaries.iter().map(|s| s.median).collect();
    let masses_mean: Vec<f64> = res.mass_summaries.iter().map(|s| s.mean).collect();
    let masses_std: Vec<f64> = res.mass_summaries.iter().map(|s| s.std_dev).collect();

    let mut flat_ci68 = Vec::with_capacity(p_count * 2);
    let mut flat_ci95 = Vec::with_capacity(p_count * 2);
    for s in &res.mass_summaries {
        flat_ci68.push(s.ci_68.0);
        flat_ci68.push(s.ci_68.1);
        flat_ci95.push(s.ci_95.0);
        flat_ci95.push(s.ci_95.1);
    }
    let ci68_arr = Array2::from_shape_vec((p_count, 2), flat_ci68)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    let ci95_arr = Array2::from_shape_vec((p_count, 2), flat_ci95)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let r_hat: Vec<f64> = res
        .parameter_summaries
        .iter()
        .map(|s| s.r_hat.unwrap_or(f64::NAN))
        .collect();
    let ess: Vec<f64> = res.parameter_summaries.iter().map(|s| s.ess).collect();
    let acceptance_rates: Vec<f64> = res
        .chains
        .iter()
        .map(|c| c.post_burnin_acceptance_rate)
        .collect();

    let total_samples = res.samples.len();
    let mut flat_samples = Vec::with_capacity(total_samples * dim);
    for s in &res.samples {
        flat_samples.extend_from_slice(s);
    }
    let samples_arr = Array2::from_shape_vec((total_samples, dim), flat_samples)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let dict = PyDict::new(py);
    dict.set_item("masses_median", masses_median.into_pyarray(py))?;
    dict.set_item("masses_mean", masses_mean.into_pyarray(py))?;
    dict.set_item("masses_std", masses_std.into_pyarray(py))?;
    dict.set_item("masses_ci68", ci68_arr)?;
    dict.set_item("masses_ci95", ci95_arr)?;
    dict.set_item("r_hat", r_hat.into_pyarray(py))?;
    dict.set_item("ess", ess.into_pyarray(py))?;
    dict.set_item("acceptance_rates", acceptance_rates.into_pyarray(py))?;
    dict.set_item("samples", samples_arr)?;
    dict.set_item("log_posteriors", res.log_posteriors.into_pyarray(py))?;
    dict.set_item("best_theta", res.best_theta.into_pyarray(py))?;
    dict.set_item("best_log_posterior", res.best_log_posterior)?;
    dict.set_item("overall_acceptance_rate", res.overall_acceptance_rate)?;
    dict.set_item(
        "post_burnin_acceptance_rate",
        res.post_burnin_acceptance_rate,
    )?;
    dict.set_item("max_r_hat", res.max_r_hat)?;
    dict.set_item("min_ess", res.min_ess)?;
    Ok(dict)
}
