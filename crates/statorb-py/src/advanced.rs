//! PyO3 bindings for `statorb` v0.2 advanced capabilities:
//! - Eggl et al. (2020) HEALPix NESTED `bias.dat` astrometric debiasing
//! - 2nd-order State Transition Tensor (STT) propagation & Park-Scheeres Gaussian transport
//! - Planetary radar delay/Doppler prediction & extended `(6 + k)` optical+radar+non-grav LSQ
//! - Öpik/Valsecchi B-plane close approaches, Valsecchi circles, LOV & ensemble impact probabilities,
//!   Palermo/Torino scales, and impact kinetic energy
//! - HelioLinC3D survey-scale tracklet linking
//! - Tempered Sequential Monte Carlo (SMC) & Cholesky-preconditioned Hamiltonian Monte Carlo (HMC)
//! - Joint multi-perturber, multi-test-asteroid Bayesian asteroid mass inversion

use std::path::PathBuf;

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use statorb_core::{
    CartesianElements, Epoch, Frame, Mat6, Orbit, OrbitalElements, TimeScale, Vec3, Vec6,
};
use statorb_dynamics::stt::{
    propagate_with_stt as core_propagate_with_stt,
    transport_gaussian_stt as core_transport_gaussian_stt, SttResult,
};
use statorb_dynamics::{
    de440_asteroids_from_spk, ForceConfig, MassivePerturber, NonGravModel, Propagator,
};
use statorb_ephem::{Body, PlanetaryEphemeris};
use statorb_inversion::bplane::{
    compute_ensemble_impact_probability as core_ensemble_impact_probability,
    compute_lov_impact_probability as core_lov_impact_probability,
    find_bplane_encounters as core_find_bplane_encounters,
    impact_energy_megatons as core_impact_energy_megatons, palermo_scale as core_palermo_scale,
    torino_scale as core_torino_scale, valsecchi_circles as core_valsecchi_circles, BPlaneConfig,
    BPlaneEncounter, ImpactProbabilityConfig, ImpactProbabilityResult, ValsecchiCircle,
    VirtualImpactor,
};
use statorb_inversion::joint_mass::{
    estimate_joint_asteroid_masses as core_estimate_joint_asteroid_masses, JointMassConfig,
    PerturberSpec as JointPerturberSpec, TestAsteroidDataset as JointTestAsteroidDataset,
};
use statorb_inversion::lsq::LeastSquaresConfig;
use statorb_inversion::lsq_extended::{
    differential_correction_extended_with_asteroids_eop as core_diff_corr_extended,
    ExtendedLsqConfig,
};
use statorb_inversion::radar::{
    predict_radar_observation_eop as core_predict_radar, RadarMeasurementKind, RadarObservation,
};
use statorb_inversion::smc::{
    hmc_orbit_sampler as core_hmc_orbit_sampler, smc_orbit_inversion as core_smc_orbit_inversion,
    HmcConfig, SmcConfig,
};
use statorb_inversion::survey_link::{
    build_tracklet, heliolinc_link_tracklets as core_heliolinc_link_tracklets, HelioLinCConfig,
};
use statorb_inversion::{OrbitEnsemble, SampleOrbit};
use statorb_io::{apply_eggl2020_debiasing_with_table, Eggl2020Table, ObservationSet};

use crate::io_bind::{obs_set_to_pydict, pydict_to_obs_set};
use crate::{
    build_observers_for_obs_set_eop, extract_mat6, extract_nx6, extract_vec3, extract_vec6,
    mat6_to_pyarray, parse_body, parse_dyn_model, parse_frame, parse_integrator, resolve_context,
    resolve_eop, to_py_err, with_propagator, EphemerisContext,
};

// ---------------------------------------------------------------------------
// Trait-object adapter wrappers (Sized bridges for generic Rust functions)
// ---------------------------------------------------------------------------

struct DynEphem<'a>(&'a dyn PlanetaryEphemeris);

impl PlanetaryEphemeris for DynEphem<'_> {
    fn body_state_heliocentric(
        &self,
        body: Body,
        epoch: Epoch,
        frame: Frame,
    ) -> statorb_core::Result<Vec6> {
        self.0.body_state_heliocentric(body, epoch, frame)
    }

    fn sun_state_barycentric(&self, epoch: Epoch, frame: Frame) -> statorb_core::Result<Vec6> {
        self.0.sun_state_barycentric(epoch, frame)
    }
}

struct DynProp<'a>(&'a dyn Propagator);

impl Propagator for DynProp<'_> {
    fn propagate_state(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> statorb_core::Result<CartesianElements> {
        self.0.propagate_state(state, from, to)
    }

    fn propagate_with_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> statorb_core::Result<(CartesianElements, Mat6)> {
        self.0.propagate_with_stm(state, from, to)
    }
}

// ---------------------------------------------------------------------------
// Conversion helpers
// ---------------------------------------------------------------------------

/// Extract an `ObservationSet` from either a Python dict or an `ObservationSet` wrapper with `.to_dict()`.
fn extract_obs_set(obj: &Bound<'_, PyAny>) -> PyResult<ObservationSet> {
    if obj.is_instance_of::<PyDict>() {
        pydict_to_obs_set(obj)
    } else if obj.hasattr("to_dict")? {
        let dict = obj.call_method0("to_dict")?;
        pydict_to_obs_set(&dict)
    } else {
        pydict_to_obs_set(obj)
    }
}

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

/// Reconstruct a Rust `OrbitEnsemble` from a Python `ensemble_dict` (or object with `.to_dict()`).
fn pydict_to_ensemble(obj: &Bound<'_, PyAny>) -> PyResult<OrbitEnsemble> {
    let owned_dict;
    let dict = if let Ok(d) = obj.cast::<PyDict>() {
        d
    } else if obj.hasattr("to_dict")? {
        owned_dict = obj.call_method0("to_dict")?;
        owned_dict
            .cast::<PyDict>()
            .map_err(|_| PyValueError::new_err("ensemble.to_dict() must return a Python dict"))?
    } else {
        return Err(PyValueError::new_err("ensemble_dict must be a Python dict"));
    };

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

fn body_to_name(body: Body) -> &'static str {
    match body {
        Body::Sun => "Sun",
        Body::Mercury => "Mercury",
        Body::Venus => "Venus",
        Body::EarthMoonBarycenter => "EMB",
        Body::Earth => "Earth",
        Body::Moon => "Moon",
        Body::Mars => "Mars",
        Body::Jupiter => "Jupiter",
        Body::Saturn => "Saturn",
        Body::Uranus => "Uranus",
        Body::Neptune => "Neptune",
        Body::Pluto => "Pluto",
    }
}

fn parse_non_grav_model(s: &str) -> PyResult<NonGravModel> {
    match s.trim().to_ascii_lowercase().as_str() {
        "yarkovsky"
        | "yarkovsky_inverse_r2"
        | "yarkovsky-inverse-r2"
        | "inverse_r2"
        | "r2"
        | "asteroid" => Ok(NonGravModel::YarkovskyInverseR2),
        "marsden" | "cometary" | "cometary_marsden" | "cometary-marsden" | "comet" => {
            Ok(NonGravModel::CometaryMarsden)
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown non_grav_model '{s}' (expected 'yarkovsky' or 'marsden')"
        ))),
    }
}

fn extract_stt_6x6x6(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[[[f64; 6]; 6]; 6]> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray3<'_, f64>>() {
        let view = arr.as_array();
        if view.shape() != [6, 6, 6] {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (6, 6, 6), got {:?}",
                view.shape()
            )));
        }
        let mut out = [[[0.0_f64; 6]; 6]; 6];
        for i in 0..6 {
            for a in 0..6 {
                for b in 0..6 {
                    out[i][a][b] = view[[i, a, b]];
                }
            }
        }
        return Ok(out);
    }
    let nested: Vec<Vec<Vec<f64>>> = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a (6, 6, 6) array")))?;
    if nested.len() != 6
        || nested
            .iter()
            .any(|m| m.len() != 6 || m.iter().any(|r| r.len() != 6))
    {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (6, 6, 6)"
        )));
    }
    let mut out = [[[0.0_f64; 6]; 6]; 6];
    for i in 0..6 {
        for a in 0..6 {
            for b in 0..6 {
                out[i][a][b] = nested[i][a][b];
            }
        }
    }
    Ok(out)
}

fn mat_vec_to_pyarray<'py>(
    py: Python<'py>,
    rows: &[Vec<f64>],
    ncols_if_empty: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let nrows = rows.len();
    let ncols = rows.first().map_or(ncols_if_empty, Vec::len);
    let mut flat = Vec::with_capacity(nrows * ncols);
    for r in rows {
        if r.len() != ncols {
            return Err(PyRuntimeError::new_err("ragged 2D matrix from Rust solver"));
        }
        flat.extend_from_slice(r);
    }
    let arr = Array2::from_shape_vec((nrows, ncols), flat)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

fn extract_opt_f64_list(obj: Option<&Bound<'_, PyAny>>, name: &str) -> PyResult<Option<Vec<f64>>> {
    match obj {
        None => Ok(None),
        Some(v) if v.is_none() => Ok(None),
        Some(v) => {
            if let Ok(arr) = v.extract::<PyReadonlyArray1<'_, f64>>() {
                return Ok(Some(arr.as_array().iter().copied().collect()));
            }
            let vec: Vec<f64> = v.extract().map_err(|_| {
                PyValueError::new_err(format!("{name} must be a 1D float sequence"))
            })?;
            Ok(Some(vec))
        }
    }
}

/// Convert a Python radar observation dict into a Rust [`RadarObservation`].
///
/// Expected keys:
/// - `epoch_mjd_utc` (UTC) or `epoch_mjd_tt` (TT)
/// - `kind`: `"delay_us"` / `"delay"` or `"doppler_hz"` / `"doppler"`
/// - `value`: observed delay (us) or Doppler (Hz) (defaults to `0.0` if `!require_measurement`)
/// - `sigma`: 1-sigma uncertainty (defaults to `1.0` if `!require_measurement`)
/// - `freq_mhz`: transmitter frequency in MHz
/// - `tx_code`: MPC code of transmitter station
/// - `rx_code`: MPC code of receiver station (defaults to `tx_code` if omitted)
/// - `designation`: optional designation string
/// - `active`: optional bool (default `true`)
fn pydict_to_radar_obs(
    obj: &Bound<'_, PyAny>,
    require_measurement: bool,
) -> PyResult<RadarObservation> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("radar_obs must be a Python dict"))?;

    let designation: String = match dict.get_item("designation")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => String::new(),
    };

    let epoch = if let Some(v) = dict.get_item("epoch_mjd_utc")? {
        if !v.is_none() {
            Epoch::from_mjd(v.extract::<f64>()?, TimeScale::Utc)
        } else if let Some(vt) = dict.get_item("epoch_mjd_tt")? {
            Epoch::from_mjd(vt.extract::<f64>()?, TimeScale::Tt)
        } else {
            return Err(PyValueError::new_err(
                "radar_obs must contain 'epoch_mjd_utc' or 'epoch_mjd_tt'",
            ));
        }
    } else if let Some(vt) = dict.get_item("epoch_mjd_tt")? {
        if !vt.is_none() {
            Epoch::from_mjd(vt.extract::<f64>()?, TimeScale::Tt)
        } else {
            return Err(PyValueError::new_err(
                "radar_obs must contain 'epoch_mjd_utc' or 'epoch_mjd_tt'",
            ));
        }
    } else {
        return Err(PyValueError::new_err(
            "radar_obs must contain 'epoch_mjd_utc' or 'epoch_mjd_tt'",
        ));
    };

    let kind_str: String = dict
        .get_item("kind")?
        .ok_or_else(|| PyValueError::new_err("radar_obs missing required key 'kind'"))?
        .extract()?;
    let kind = match kind_str.trim().to_ascii_lowercase().as_str() {
        "delay_us" | "delay" | "us" | "usec" | "delay_microsec" => {
            RadarMeasurementKind::DelayMicrosec
        }
        "doppler_hz" | "doppler" | "hz" => RadarMeasurementKind::DopplerHz,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown radar observation kind '{kind_str}' (expected 'delay_us'/'delay' or 'doppler_hz'/'doppler')"
            )))
        }
    };

    let value: f64 = match dict.get_item("value")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ if !require_measurement => 0.0,
        _ => {
            return Err(PyValueError::new_err(
                "radar_obs missing required key 'value'",
            ))
        }
    };

    let sigma: f64 = match dict.get_item("sigma")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ if !require_measurement => 1.0,
        _ => {
            return Err(PyValueError::new_err(
                "radar_obs missing required key 'sigma'",
            ))
        }
    };

    let freq_mhz: f64 = match dict.get_item("freq_mhz")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ if kind == RadarMeasurementKind::DelayMicrosec => 0.0,
        _ => {
            return Err(PyValueError::new_err(
                "radar_obs missing required key 'freq_mhz'",
            ))
        }
    };

    let tx_code: String = dict
        .get_item("tx_code")?
        .ok_or_else(|| PyValueError::new_err("radar_obs missing required key 'tx_code'"))?
        .extract()?;
    let rx_code: String = match dict.get_item("rx_code")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => tx_code.clone(),
    };

    let active: bool = match dict.get_item("active")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => true,
    };

    Ok(RadarObservation {
        designation,
        epoch,
        kind,
        value,
        sigma,
        freq_mhz,
        tx_code,
        rx_code,
        active,
    })
}

fn bplane_encounter_to_pydict<'py>(
    py: Python<'py>,
    enc: &BPlaneEncounter,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("body", body_to_name(enc.body))?;
    dict.set_item("epoch_ca_mjd_tt", enc.epoch_ca.mjd_tt())?;
    dict.set_item("r_ca_km", enc.r_ca_km)?;
    dict.set_item("v_rel_km_s", enc.v_rel_km_s)?;
    dict.set_item("v_inf_km_s", enc.v_inf_km_s)?;
    dict.set_item("xi_km", enc.xi_km)?;
    dict.set_item("zeta_km", enc.zeta_km)?;
    dict.set_item("b_km", enc.b_km)?;
    dict.set_item("capture_radius_km", enc.capture_radius_km)?;
    dict.set_item("body_radius_km", enc.body_radius_km)?;
    dict.set_item("s_hat", enc.s_hat.0.to_vec().into_pyarray(py))?;
    dict.set_item("t_hat", enc.t_hat.0.to_vec().into_pyarray(py))?;
    dict.set_item("r_hat", enc.r_hat.0.to_vec().into_pyarray(py))?;
    dict.set_item("sigma_xi_km", enc.sigma_xi_km)?;
    dict.set_item("sigma_zeta_km", enc.sigma_zeta_km)?;
    dict.set_item("corr_xi_zeta", enc.corr_xi_zeta)?;
    dict.set_item("ellipse_semi_major_km", enc.ellipse_semi_major_km)?;
    dict.set_item("ellipse_semi_minor_km", enc.ellipse_semi_minor_km)?;
    dict.set_item("ellipse_angle_rad", enc.ellipse_angle_rad)?;
    dict.set_item("linear_impact_probability", enc.linear_impact_probability)?;
    Ok(dict)
}

fn pydict_to_bplane_encounter(obj: &Bound<'_, PyAny>) -> PyResult<BPlaneEncounter> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("encounter_dict must be a Python dict"))?;

    let body = match dict.get_item("body")? {
        Some(v) if !v.is_none() => parse_body(&v.extract::<String>()?)?,
        _ => Body::Earth,
    };

    let req_f64 = |key: &str| -> PyResult<f64> {
        dict.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("encounter_dict missing '{key}'")))?
            .extract()
    };
    let opt_f64 = |key: &str, default: f64| -> PyResult<f64> {
        match dict.get_item(key)? {
            Some(v) if !v.is_none() => v.extract(),
            _ => Ok(default),
        }
    };

    let v_inf_km_s = req_f64("v_inf_km_s")?;
    let xi_km = req_f64("xi_km")?;
    let zeta_km = req_f64("zeta_km")?;
    let s_hat_obj = dict
        .get_item("s_hat")?
        .ok_or_else(|| PyValueError::new_err("encounter_dict missing 's_hat'"))?;
    let s_hat = extract_vec3(&s_hat_obj, "s_hat")?;
    let t_hat = match dict.get_item("t_hat")? {
        Some(v) if !v.is_none() => extract_vec3(&v, "t_hat")?,
        _ => Vec3::ZERO,
    };
    let r_hat = match dict.get_item("r_hat")? {
        Some(v) if !v.is_none() => extract_vec3(&v, "r_hat")?,
        _ => Vec3::ZERO,
    };

    let epoch_ca = Epoch::from_mjd(opt_f64("epoch_ca_mjd_tt", 51_544.5)?, TimeScale::Tt);
    let b_km = opt_f64("b_km", xi_km.hypot(zeta_km))?;

    Ok(BPlaneEncounter {
        body,
        epoch_ca,
        r_ca_km: opt_f64("r_ca_km", b_km)?,
        v_rel_km_s: opt_f64("v_rel_km_s", v_inf_km_s)?,
        v_inf_km_s,
        xi_km,
        zeta_km,
        b_km,
        capture_radius_km: opt_f64("capture_radius_km", 0.0)?,
        body_radius_km: opt_f64("body_radius_km", 0.0)?,
        s_hat,
        t_hat,
        r_hat,
        sigma_xi_km: opt_f64("sigma_xi_km", 0.0)?,
        sigma_zeta_km: opt_f64("sigma_zeta_km", 0.0)?,
        corr_xi_zeta: opt_f64("corr_xi_zeta", 0.0)?,
        ellipse_semi_major_km: opt_f64("ellipse_semi_major_km", 0.0)?,
        ellipse_semi_minor_km: opt_f64("ellipse_semi_minor_km", 0.0)?,
        ellipse_angle_rad: opt_f64("ellipse_angle_rad", 0.0)?,
        linear_impact_probability: opt_f64("linear_impact_probability", 0.0)?,
    })
}

fn valsecchi_circle_to_pydict<'py>(
    py: Python<'py>,
    c: &ValsecchiCircle,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("k", c.k_planet_revs)?;
    dict.set_item("h", c.h_asteroid_revs)?;
    dict.set_item("k_planet_revs", c.k_planet_revs)?;
    dict.set_item("h_asteroid_revs", c.h_asteroid_revs)?;
    dict.set_item("d_km", c.d_km)?;
    dict.set_item("r_km", c.r_km)?;
    dict.set_item("post_a_ratio", c.post_a_ratio)?;
    dict.set_item("cos_theta_post", c.cos_theta_post)?;
    dict.set_item("min_distance_km", c.min_distance_km)?;
    dict.set_item("reachable", true)?;
    Ok(dict)
}

fn virtual_impactor_to_pydict<'py>(
    py: Python<'py>,
    vi: &VirtualImpactor,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("sigma_vi", vi.sigma_vi)?;
    dict.set_item("epoch_ca_mjd_tt", vi.epoch_ca.mjd_tt())?;
    dict.set_item("b_min_km", vi.b_min_km)?;
    dict.set_item("r_ca_km", vi.r_ca_km)?;
    dict.set_item("capture_radius_km", vi.capture_radius_km)?;
    dict.set_item("v_inf_km_s", vi.v_inf_km_s)?;
    dict.set_item("impact_probability", vi.impact_probability)?;
    dict.set_item("palermo_scale", vi.palermo_scale)?;
    dict.set_item("torino_scale", vi.torino_scale)?;
    dict.set_item("encounter", bplane_encounter_to_pydict(py, &vi.encounter)?)?;
    Ok(dict)
}

fn impact_result_to_pydict<'py>(
    py: Python<'py>,
    res: &ImpactProbabilityResult,
) -> PyResult<Bound<'py, PyDict>> {
    let vi_list = PyList::empty(py);
    for vi in &res.virtual_impactors {
        vi_list.append(virtual_impactor_to_pydict(py, vi)?)?;
    }

    let dict = PyDict::new(py);
    dict.set_item("body", body_to_name(res.body))?;
    dict.set_item("epoch0_mjd_tt", res.epoch0.mjd_tt())?;
    dict.set_item("to_epoch_mjd_tt", res.to_epoch.mjd_tt())?;
    dict.set_item("impact_probability", res.impact_probability)?;
    dict.set_item("cumulative_ip", res.impact_probability)?;
    dict.set_item("linear_impact_probability", res.linear_impact_probability)?;
    dict.set_item("ci95_lower", res.ci95_lower)?;
    dict.set_item("ci95_upper", res.ci95_upper)?;
    dict.set_item("min_distance_km", res.min_distance_km)?;
    dict.set_item(
        "min_distance_epoch_mjd_tt",
        res.min_distance_epoch.map(|e| e.mjd_tt()),
    )?;
    dict.set_item("diameter_m", res.diameter_m)?;
    dict.set_item("energy_megatons", res.energy_megatons)?;
    dict.set_item("palermo_scale", res.palermo_scale)?;
    dict.set_item("max_palermo", res.palermo_scale)?;
    dict.set_item("torino_scale", res.torino_scale)?;
    dict.set_item("max_torino", res.torino_scale)?;
    dict.set_item("n_samples", res.n_samples)?;
    dict.set_item("n_impacts", res.n_impacts)?;
    dict.set_item("virtual_impactors", vi_list)?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// 1. Eggl et al. (2020) Star-Catalog Debiasing
// ---------------------------------------------------------------------------

/// Apply Eggl et al. (2020) HEALPix NESTED star-catalog debiasing from a `bias.dat` file
/// to an observation dictionary (GIL released).
#[pyfunction]
#[pyo3(signature = (obs_dict, bias_dat_path))]
pub(crate) fn apply_eggl2020_debiasing_file<'py>(
    py: Python<'py>,
    obs_dict: &Bound<'_, PyAny>,
    bias_dat_path: PathBuf,
) -> PyResult<Bound<'py, PyDict>> {
    let mut obs_set = extract_obs_set(obs_dict)?;
    py.detach(|| -> statorb_core::Result<()> {
        let table = Eggl2020Table::from_bias_dat_file(&bias_dat_path)?;
        apply_eggl2020_debiasing_with_table(&mut obs_set, Some(&table));
        Ok(())
    })
    .map_err(to_py_err)?;
    obs_set_to_pydict(py, &obs_set)
}

// ---------------------------------------------------------------------------
// 2 & 3. 2nd-Order State Transition Tensor (STT) & Nonlinear Gaussian Transport
// ---------------------------------------------------------------------------

/// Propagate a 6D Cartesian state together with its exact 1st-order STM (6x6) and
/// 2nd-order State Transition Tensor (6x6x6) from `epoch0_mjd_tt` to `target_mjd_tt` (GIL released).
#[pyfunction]
#[pyo3(signature = (
    state0,
    epoch0_mjd_tt,
    target_mjd_tt,
    relativity=true,
    frame="ecliptic",
    tol=1e-11,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_with_stt<'py>(
    py: Python<'py>,
    state0: &Bound<'_, PyAny>,
    epoch0_mjd_tt: f64,
    target_mjd_tt: f64,
    relativity: bool,
    frame: &str,
    tol: f64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let st0_arr = extract_vec6(state0, "state0")?;
    let fr = parse_frame(frame)?;
    let (ephem, _cat, _ast_spk) = resolve_context(ctx);
    let ep0 = Epoch::from_mjd(epoch0_mjd_tt, TimeScale::Tt);
    let ep1 = Epoch::from_mjd(target_mjd_tt, TimeScale::Tt);
    let cart0 = CartesianElements::from_vec6(Vec6(st0_arr), fr);
    let force_cfg = ForceConfig {
        relativity,
        ..ForceConfig::default()
    };

    let res = py
        .detach(|| {
            let dyn_ephem = DynEphem(ephem.as_ref());
            core_propagate_with_stt(&cart0, ep0, ep1, &force_cfg, &dyn_ephem, tol)
        })
        .map_err(to_py_err)?;

    let mut flat_stt = Vec::with_capacity(216);
    for mat in &res.stt {
        for row in mat {
            flat_stt.extend_from_slice(row);
        }
    }
    let stt_arr = Array3::from_shape_vec((6, 6, 6), flat_stt)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let dict = PyDict::new(py);
    dict.set_item("state", res.state.to_vec6().0.to_vec().into_pyarray(py))?;
    dict.set_item("stm", mat6_to_pyarray(py, res.stm))?;
    dict.set_item("stt", stt_arr)?;
    dict.set_item("epoch_mjd_tt", target_mjd_tt)?;
    Ok(dict)
}

/// Analytically transport a Gaussian uncertainty `cov0` (6x6) through a 2nd-order STT
/// using Park & Scheeres (2006) exact nonlinear moment equations.
#[pyfunction]
#[pyo3(signature = (state, stm, stt, cov0))]
pub(crate) fn transport_gaussian_stt<'py>(
    py: Python<'py>,
    state: &Bound<'_, PyAny>,
    stm: &Bound<'_, PyAny>,
    stt: &Bound<'_, PyAny>,
    cov0: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let state_arr = extract_vec6(state, "state")?;
    let stm_mat = extract_mat6(stm, "stm")?;
    let stt_arr = extract_stt_6x6x6(stt, "stt")?;
    let cov0_mat = extract_mat6(cov0, "cov0")?;

    let stt_res = SttResult {
        state: CartesianElements::from_vec6(Vec6(state_arr), Frame::Ecliptic),
        stm: stm_mat,
        stt: stt_arr,
    };
    let mom = core_transport_gaussian_stt(&stt_res, &cov0_mat);

    let dict = PyDict::new(py);
    dict.set_item("mean_shift", mom.mean_shift.0.to_vec().into_pyarray(py))?;
    dict.set_item("mean_state", mom.mean_state.0.to_vec().into_pyarray(py))?;
    dict.set_item("cov_linear", mat6_to_pyarray(py, mom.cov_linear))?;
    dict.set_item("cov_stt", mat6_to_pyarray(py, mom.cov_stt))?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// 4. Planetary Radar Delay & Doppler Prediction
// ---------------------------------------------------------------------------

/// Predict a planetary radar observation (round-trip delay in microseconds and Doppler shift
/// in Hz) with barycentric solar-reflex geometry and 1PN solar Shapiro delay (GIL released).
#[pyfunction]
#[pyo3(signature = (
    state0,
    epoch0_mjd_tt,
    radar_obs,
    dyn_model="N",
    integrator="ias15",
    relativity=true,
    frame="ecliptic",
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn predict_radar<'py>(
    py: Python<'py>,
    state0: &Bound<'_, PyAny>,
    epoch0_mjd_tt: f64,
    radar_obs: &Bound<'_, PyAny>,
    dyn_model: &str,
    integrator: &str,
    relativity: bool,
    frame: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let st0_arr = extract_vec6(state0, "state0")?;
    let obs = pydict_to_radar_obs(radar_obs, false)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let eop = resolve_eop(ctx);
    let ep0 = Epoch::from_mjd(epoch0_mjd_tt, TimeScale::Tt);
    let cart0 = CartesianElements::from_vec6(Vec6(st0_arr), fr);

    let pred = py
        .detach(|| {
            with_propagator(
                dyn_kind,
                int_kind,
                relativity,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    core_predict_radar(
                        &cart0,
                        ep0,
                        &obs,
                        prop,
                        ephem.as_ref(),
                        cat.as_ref(),
                        eop.as_deref(),
                    )
                },
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("value", pred.value)?;
    dict.set_item("delay_us", pred.delay_us)?;
    dict.set_item("doppler_hz", pred.doppler_hz)?;
    dict.set_item("shapiro_us", pred.shapiro_us)?;
    dict.set_item("tau_up_days", pred.tau_up_days)?;
    dict.set_item("tau_down_days", pred.tau_down_days)?;
    dict.set_item("bounce_epoch_mjd_tt", pred.bounce_epoch.mjd_tt())?;
    dict.set_item("tx_epoch_mjd_tt", pred.tx_epoch.mjd_tt())?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// 5. Extended (6 + k) Optical + Radar + Non-Gravitational Differential Correction
// ---------------------------------------------------------------------------

/// Extended `(6 + k)`-parameter Levenberg-Marquardt differential correction combining
/// optical astrometry, planetary radar delay/Doppler, and non-gravitational `(A1, A2, A3)`
/// estimation using IAS15 augmented variational equations (GIL released).
#[pyfunction]
#[pyo3(signature = (
    initial_state,
    epoch_mjd_tt,
    optical_obs,
    radar_obs=None,
    fit_a1=false,
    fit_a2=false,
    fit_a3=false,
    initial_non_grav=(0.0, 0.0, 0.0),
    non_grav_model="yarkovsky",
    prior_non_grav_sigma=None,
    relativity=true,
    frame="ecliptic",
    outlier_rejection=true,
    outlier_sigma=3.0,
    max_iterations=25,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn differential_correction_extended<'py>(
    py: Python<'py>,
    initial_state: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    optical_obs: &Bound<'_, PyAny>,
    radar_obs: Option<&Bound<'_, PyAny>>,
    fit_a1: bool,
    fit_a2: bool,
    fit_a3: bool,
    initial_non_grav: (f64, f64, f64),
    non_grav_model: &str,
    prior_non_grav_sigma: Option<&Bound<'_, PyAny>>,
    relativity: bool,
    frame: &str,
    outlier_rejection: bool,
    outlier_sigma: f64,
    max_iterations: usize,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let st0_arr = extract_vec6(initial_state, "initial_state")?;
    let opt_set = extract_obs_set(optical_obs)?;
    let fr = parse_frame(frame)?;
    let ng_model = parse_non_grav_model(non_grav_model)?;

    let rad_vec: Vec<RadarObservation> = match radar_obs {
        None => Vec::new(),
        Some(obj) if obj.is_none() => Vec::new(),
        Some(obj) => {
            let items: Vec<Bound<'_, PyAny>> = obj.extract().map_err(|_| {
                PyValueError::new_err("radar_obs must be a sequence of radar dicts")
            })?;
            let mut out = Vec::with_capacity(items.len());
            for item in &items {
                out.push(pydict_to_radar_obs(item, true)?);
            }
            out
        }
    };

    let prior_ng: Option<[f64; 3]> = match prior_non_grav_sigma {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => {
            let v = extract_vec3(obj, "prior_non_grav_sigma")?;
            Some(v.0)
        }
    };

    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let eop = resolve_eop(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);
    let init_cart = CartesianElements::from_vec6(Vec6(st0_arr), fr);

    let force_cfg = ForceConfig {
        relativity,
        non_grav_model: ng_model,
        ..ForceConfig::default()
    };
    let ext_cfg = ExtendedLsqConfig {
        lsq: LeastSquaresConfig {
            max_iterations,
            outlier_rejection,
            outlier_sigma,
            ..LeastSquaresConfig::default()
        },
        fit_a1,
        fit_a2,
        fit_a3,
        initial_non_grav: [initial_non_grav.0, initial_non_grav.1, initial_non_grav.2],
        non_grav_model: ng_model,
        prior_non_grav_sigma: prior_ng,
        ..ExtendedLsqConfig::default()
    };

    let res = py
        .detach(|| {
            let observers = build_observers_for_obs_set_eop(
                &opt_set,
                ephem.as_ref(),
                cat.as_ref(),
                eop.as_deref(),
            )?;
            // Attach the 16 DE440/DE441 massive main-belt asteroids whenever the context
            // carries an active `sb441-n16.bsp` kernel (same policy as `with_propagator`).
            let ast_perturbers = ast_spk
                .as_deref()
                .map(de440_asteroids_from_spk)
                .unwrap_or_default();
            let ast_refs: Vec<&dyn MassivePerturber> = ast_perturbers
                .iter()
                .map(|p| p as &dyn MassivePerturber)
                .collect();
            core_diff_corr_extended(
                &init_cart,
                epoch,
                &opt_set,
                &observers,
                &rad_vec,
                ephem.as_ref(),
                cat.as_ref(),
                eop.as_deref(),
                &force_cfg,
                &ast_refs,
                &ext_cfg,
            )
        })
        .map_err(to_py_err)?;

    let dim = res.fitted_param_names.len();
    let cov_arr = mat_vec_to_pyarray(py, &res.covariance, dim)?;

    let dict = PyDict::new(py);
    dict.set_item("state", res.state.to_vec6().0.to_vec().into_pyarray(py))?;
    dict.set_item("epoch_mjd_tt", res.epoch.mjd_tt())?;
    dict.set_item("non_grav", res.non_grav.to_vec().into_pyarray(py))?;
    dict.set_item("fitted_param_names", res.fitted_param_names)?;
    dict.set_item("covariance", cov_arr)?;
    dict.set_item(
        "optical_residuals_ra_arcsec",
        res.optical_residuals_ra_arcsec.into_pyarray(py),
    )?;
    dict.set_item(
        "optical_residuals_dec_arcsec",
        res.optical_residuals_dec_arcsec.into_pyarray(py),
    )?;
    dict.set_item("radar_residuals", res.radar_residuals.into_pyarray(py))?;
    dict.set_item("chi2_optical", res.chi2_optical)?;
    dict.set_item("chi2_radar", res.chi2_radar)?;
    dict.set_item("chi2_total", res.chi2_total)?;
    dict.set_item("reduced_chi2", res.reduced_chi2)?;
    dict.set_item("optical_rms_arcsec", res.optical_rms_arcsec)?;
    dict.set_item("radar_rms_normalized", res.radar_rms_normalized)?;
    dict.set_item("iterations", res.iterations)?;
    dict.set_item("outer_passes", res.outer_passes)?;
    dict.set_item("converged", res.converged)?;
    dict.set_item(
        "optical_active_mask",
        res.optical_active_mask.into_pyarray(py),
    )?;
    dict.set_item("radar_active_mask", res.radar_active_mask.into_pyarray(py))?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// 6–10. B-Plane Encounters, Valsecchi Circles & Planetary Defense Impact Risk
// ---------------------------------------------------------------------------

/// Detect and analyze all hyperbolic close approaches to `body` between `epoch0_mjd_tt`
/// and `to_epoch_mjd_tt` on the Öpik/Valsecchi B-plane (GIL released).
#[pyfunction]
#[pyo3(signature = (
    state0,
    epoch0_mjd_tt,
    to_epoch_mjd_tt,
    body="Earth",
    cov0=None,
    frame="ecliptic",
    relativity=true,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_bplane_encounters<'py>(
    py: Python<'py>,
    state0: &Bound<'_, PyAny>,
    epoch0_mjd_tt: f64,
    to_epoch_mjd_tt: f64,
    body: &str,
    cov0: Option<&Bound<'_, PyAny>>,
    frame: &str,
    relativity: bool,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyList>> {
    let st0_arr = extract_vec6(state0, "state0")?;
    let body_enum = parse_body(body)?;
    let fr = parse_frame(frame)?;
    let cov0_opt = match cov0 {
        None => None,
        Some(obj) if obj.is_none() => None,
        Some(obj) => Some(extract_mat6(obj, "cov0")?),
    };
    let (ephem, _cat, _ast_spk) = resolve_context(ctx);
    let ep0 = Epoch::from_mjd(epoch0_mjd_tt, TimeScale::Tt);
    let ep1 = Epoch::from_mjd(to_epoch_mjd_tt, TimeScale::Tt);
    let cart0 = CartesianElements::from_vec6(Vec6(st0_arr), fr);
    let cfg = BPlaneConfig {
        force_config: ForceConfig {
            relativity,
            ..ForceConfig::default()
        },
        ..BPlaneConfig::default()
    };

    let encounters = py
        .detach(|| {
            core_find_bplane_encounters(&cart0, ep0, cov0_opt, ep1, body_enum, &cfg, ephem.as_ref())
        })
        .map_err(to_py_err)?;

    let list = PyList::empty(py);
    for enc in &encounters {
        list.append(bplane_encounter_to_pydict(py, enc)?)?;
    }
    Ok(list)
}

/// Compute Valsecchi resonant return circles in the Öpik `(xi, zeta)` B-plane for a list
/// of `(k, h)` mean-motion resonances.
#[pyfunction]
#[pyo3(signature = (encounter_dict, planet_vel_au_day, resonances))]
pub(crate) fn valsecchi_circles<'py>(
    py: Python<'py>,
    encounter_dict: &Bound<'_, PyAny>,
    planet_vel_au_day: &Bound<'_, PyAny>,
    resonances: Vec<(u32, u32)>,
) -> PyResult<Bound<'py, PyList>> {
    let enc = pydict_to_bplane_encounter(encounter_dict)?;
    let vp = extract_vec3(planet_vel_au_day, "planet_vel_au_day")?;
    let circles = core_valsecchi_circles(&enc, vp, &resonances).map_err(to_py_err)?;
    let list = PyList::empty(py);
    for c in &circles {
        list.append(valsecchi_circle_to_pydict(py, c)?)?;
    }
    Ok(list)
}

/// Compute planetary defense impact probability along the Line of Variations (LOV)
/// using Rayon-parallel IAS15 propagation (GIL released).
#[pyfunction]
#[pyo3(signature = (
    state0,
    cov0,
    epoch0_mjd_tt,
    to_epoch_mjd_tt,
    body="Earth",
    abs_mag_h=20.0,
    n_sigma=101,
    sigma_max=5.0,
    frame="ecliptic",
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn lov_impact_probability<'py>(
    py: Python<'py>,
    state0: &Bound<'_, PyAny>,
    cov0: &Bound<'_, PyAny>,
    epoch0_mjd_tt: f64,
    to_epoch_mjd_tt: f64,
    body: &str,
    abs_mag_h: f64,
    n_sigma: usize,
    sigma_max: f64,
    frame: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let st0_arr = extract_vec6(state0, "state0")?;
    let cov0_mat = extract_mat6(cov0, "cov0")?;
    let body_enum = parse_body(body)?;
    let fr = parse_frame(frame)?;
    let (ephem, _cat, _ast_spk) = resolve_context(ctx);
    let ep0 = Epoch::from_mjd(epoch0_mjd_tt, TimeScale::Tt);
    let ep1 = Epoch::from_mjd(to_epoch_mjd_tt, TimeScale::Tt);
    let cart0 = CartesianElements::from_vec6(Vec6(st0_arr), fr);

    let cfg = ImpactProbabilityConfig {
        n_sigma,
        sigma_max,
        ..ImpactProbabilityConfig::default()
    };

    let res = py
        .detach(|| {
            core_lov_impact_probability(
                &cart0,
                &cov0_mat,
                ep0,
                ep1,
                body_enum,
                abs_mag_h,
                &cfg,
                ephem.as_ref(),
            )
        })
        .map_err(to_py_err)?;

    impact_result_to_pydict(py, &res)
}

/// Propagate every clone in an orbit ensemble in parallel via IAS15 and compute weighted
/// impact probability, 95% Wilson CI, and Palermo / Torino hazard scales (GIL released).
#[pyfunction]
#[pyo3(signature = (ensemble_dict, to_epoch_mjd_tt, body="Earth", abs_mag_h=20.0, ctx=None))]
pub(crate) fn ensemble_impact_probability<'py>(
    py: Python<'py>,
    ensemble_dict: &Bound<'_, PyAny>,
    to_epoch_mjd_tt: f64,
    body: &str,
    abs_mag_h: f64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let ens = pydict_to_ensemble(ensemble_dict)?;
    let body_enum = parse_body(body)?;
    let (ephem, _cat, _ast_spk) = resolve_context(ctx);
    let to_ep = Epoch::from_mjd(to_epoch_mjd_tt, TimeScale::Tt);

    let res = py
        .detach(|| {
            core_ensemble_impact_probability(&ens, to_ep, body_enum, abs_mag_h, ephem.as_ref())
        })
        .map_err(to_py_err)?;

    impact_result_to_pydict(py, &res)
}

/// Palermo Technical Impact Hazard Scale (Chesley et al. 2002).
#[pyfunction]
pub(crate) fn palermo_scale(ip: f64, dt_years: f64, energy_megatons: f64) -> f64 {
    core_palermo_scale(ip, dt_years, energy_megatons)
}

/// Torino Impact Hazard Scale integer rating `0..=10` (Binzel 2000; NASA CNEOS 2005).
#[pyfunction]
pub(crate) fn torino_scale(ip: f64, energy_megatons: f64) -> u8 {
    core_torino_scale(ip, energy_megatons)
}

/// Estimate spherical asteroid diameter (m) and Earth-impact kinetic energy (megatons TNT).
#[pyfunction]
#[pyo3(signature = (abs_mag_h, v_inf_km_s, albedo=0.14, density_kg_m3=2600.0))]
pub(crate) fn impact_energy_megatons(
    abs_mag_h: f64,
    v_inf_km_s: f64,
    albedo: f64,
    density_kg_m3: f64,
) -> (f64, f64) {
    core_impact_energy_megatons(abs_mag_h, v_inf_km_s, albedo, density_kg_m3)
}

// ---------------------------------------------------------------------------
// 11. Survey-Scale Tracklet Linking (HelioLinC3D)
// ---------------------------------------------------------------------------

/// Link a list of short-arc observation tracklets into verified multi-night orbits using
/// HelioLinC3D (Holman et al. 2018) with Rayon-parallel shell clustering (GIL released).
#[pyfunction]
#[pyo3(signature = (
    obs_sets,
    ref_epoch_mjd_tt,
    r_shells_au=None,
    rdot_shells_au_day=None,
    cluster_radius_rad=0.008,
    velocity_tol_au_day=0.003,
    min_tracklets=3,
    max_rms_arcsec=2.5,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn heliolinc_link_tracklets<'py>(
    py: Python<'py>,
    obs_sets: &Bound<'_, PyAny>,
    ref_epoch_mjd_tt: f64,
    r_shells_au: Option<&Bound<'_, PyAny>>,
    rdot_shells_au_day: Option<&Bound<'_, PyAny>>,
    cluster_radius_rad: f64,
    velocity_tol_au_day: f64,
    min_tracklets: usize,
    max_rms_arcsec: f64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyList>> {
    let items: Vec<Bound<'_, PyAny>> = obs_sets
        .extract()
        .map_err(|_| PyValueError::new_err("obs_sets must be a sequence of obs_dict dicts"))?;
    let mut rust_sets = Vec::with_capacity(items.len());
    for item in &items {
        rust_sets.push(extract_obs_set(item)?);
    }

    let ref_epoch = Epoch::from_mjd(ref_epoch_mjd_tt, TimeScale::Tt);
    let default_cfg = HelioLinCConfig::with_ref_epoch(ref_epoch);
    let r_shells = extract_opt_f64_list(r_shells_au, "r_shells_au")?;
    let rdot_shells = extract_opt_f64_list(rdot_shells_au_day, "rdot_shells_au_day")?;

    let cfg = HelioLinCConfig {
        ref_epoch,
        r_shells_au: r_shells.unwrap_or(default_cfg.r_shells_au),
        rdot_shells_au_day: rdot_shells.unwrap_or(default_cfg.rdot_shells_au_day),
        cluster_radius_rad,
        velocity_tol_au_day,
        min_tracklets,
        max_rms_arcsec,
    };

    let (ephem, cat, _ast_spk) = resolve_context(ctx);
    let eop = resolve_eop(ctx);

    let linkages = py
        .detach(|| {
            let mut tracklets = Vec::with_capacity(rust_sets.len());
            let mut all_observers = Vec::with_capacity(rust_sets.len());
            for (i, obs_set) in rust_sets.iter().enumerate() {
                let observers = build_observers_for_obs_set_eop(
                    obs_set,
                    ephem.as_ref(),
                    cat.as_ref(),
                    eop.as_deref(),
                )?;
                let trk = build_tracklet(i, obs_set, &observers)?;
                tracklets.push(trk);
                all_observers.push(observers);
            }
            core_heliolinc_link_tracklets(&tracklets, &all_observers, &cfg)
        })
        .map_err(to_py_err)?;

    let list = PyList::empty(py);
    for cand in &linkages {
        let dict = PyDict::new(py);
        dict.set_item("tracklet_ids", &cand.tracklet_ids)?;
        dict.set_item("state", cand.orbit.to_vec6().0.to_vec().into_pyarray(py))?;
        dict.set_item(
            "frame",
            match cand.orbit.frame {
                Frame::Ecliptic => "ecliptic",
                Frame::Equatorial => "equatorial",
            },
        )?;
        dict.set_item("epoch_mjd_tt", cand.epoch.mjd_tt())?;
        dict.set_item("rms_arcsec", cand.rms_arcsec)?;
        dict.set_item("chi2", cand.chi2)?;
        dict.set_item("shell_r_au", cand.shell_r_au)?;
        list.append(dict)?;
    }
    Ok(list)
}

// ---------------------------------------------------------------------------
// 12 & 13. Tempered Sequential Monte Carlo (SMC) & Preconditioned HMC Samplers
// ---------------------------------------------------------------------------

/// Adaptive tempered Sequential Monte Carlo (SMC) Bayesian orbit inversion with marginal
/// log-evidence `log Z` computation (GIL released).
#[pyfunction]
#[pyo3(signature = (
    initial_ensemble,
    obs_dict,
    n_particles=256,
    ess_ratio=0.5,
    mcmc_steps=5,
    max_stages=40,
    dyn_model="2",
    integrator="ias15",
    relativity=true,
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn smc_orbit_inversion<'py>(
    py: Python<'py>,
    initial_ensemble: &Bound<'_, PyAny>,
    obs_dict: &Bound<'_, PyAny>,
    n_particles: usize,
    ess_ratio: f64,
    mcmc_steps: usize,
    max_stages: usize,
    dyn_model: &str,
    integrator: &str,
    relativity: bool,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let ens = pydict_to_ensemble(initial_ensemble)?;
    let obs_set = extract_obs_set(obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let eop = resolve_eop(ctx);

    let ens_frame = ens
        .samples
        .first()
        .map(|s| match s.orbit.elements {
            OrbitalElements::Cartesian(c) => c.frame,
            _ => Frame::Ecliptic,
        })
        .unwrap_or(Frame::Ecliptic);

    let cfg = SmcConfig {
        n_particles,
        ess_ratio,
        mcmc_steps_per_stage: mcmc_steps,
        max_stages,
        seed,
    };

    let res = py
        .detach(|| {
            let observers = build_observers_for_obs_set_eop(
                &obs_set,
                ephem.as_ref(),
                cat.as_ref(),
                eop.as_deref(),
            )?;
            let dyn_ephem = DynEphem(ephem.as_ref());
            with_propagator(
                dyn_kind,
                int_kind,
                relativity,
                ens_frame,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    let dyn_prop = DynProp(prop);
                    core_smc_orbit_inversion(
                        &ens,
                        &obs_set,
                        &observers,
                        &dyn_prop,
                        Some(&dyn_ephem),
                        &cfg,
                    )
                },
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("ensemble", ensemble_to_pydict(py, &res.ensemble)?)?;
    dict.set_item("log_evidence", res.log_evidence)?;
    dict.set_item("n_stages", res.n_stages)?;
    dict.set_item("betas", res.betas.into_pyarray(py))?;
    dict.set_item("final_ess", res.final_ess)?;
    Ok(dict)
}

/// Cholesky-preconditioned Hamiltonian Monte Carlo (HMC) orbit posterior sampler with
/// exact STM gradients and Nesterov dual-averaging step-size adaptation (GIL released).
#[pyfunction]
#[pyo3(signature = (
    init_state,
    init_cov,
    epoch_mjd_tt,
    obs_dict,
    n_samples=200,
    n_warmup=100,
    n_leapfrog=10,
    step_size=0.5,
    target_accept=0.65,
    dyn_model="2",
    integrator="ias15",
    relativity=true,
    frame="ecliptic",
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn hmc_orbit_sampler<'py>(
    py: Python<'py>,
    init_state: &Bound<'_, PyAny>,
    init_cov: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
    obs_dict: &Bound<'_, PyAny>,
    n_samples: usize,
    n_warmup: usize,
    n_leapfrog: usize,
    step_size: f64,
    target_accept: f64,
    dyn_model: &str,
    integrator: &str,
    relativity: bool,
    frame: &str,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let st0_arr = extract_vec6(init_state, "init_state")?;
    let cov0 = extract_mat6(init_cov, "init_cov")?;
    let obs_set = extract_obs_set(obs_dict)?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let eop = resolve_eop(ctx);
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);
    let cart0 = CartesianElements::from_vec6(Vec6(st0_arr), fr);

    let cfg = HmcConfig {
        n_samples,
        n_warmup,
        n_leapfrog,
        step_size,
        target_accept,
        seed,
    };

    let res = py
        .detach(|| {
            let observers = build_observers_for_obs_set_eop(
                &obs_set,
                ephem.as_ref(),
                cat.as_ref(),
                eop.as_deref(),
            )?;
            let dyn_ephem = DynEphem(ephem.as_ref());
            with_propagator(
                dyn_kind,
                int_kind,
                relativity,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    let dyn_prop = DynProp(prop);
                    core_hmc_orbit_sampler(
                        &cart0,
                        &cov0,
                        epoch,
                        &obs_set,
                        &observers,
                        &dyn_prop,
                        Some(&dyn_ephem),
                        &cfg,
                    )
                },
            )
        })
        .map_err(to_py_err)?;

    let dict = PyDict::new(py);
    dict.set_item("ensemble", ensemble_to_pydict(py, &res.ensemble)?)?;
    dict.set_item("acceptance_rate", res.acceptance_rate)?;
    dict.set_item("adapted_step_size", res.adapted_step_size)?;
    dict.set_item("ess_min", res.ess_min)?;
    Ok(dict)
}

// ---------------------------------------------------------------------------
// 14. Joint Multi-Perturber, Multi-Test-Asteroid Bayesian Mass Inversion
// ---------------------------------------------------------------------------

fn parse_joint_perturber(obj: &Bound<'_, PyAny>, idx: usize) -> PyResult<JointPerturberSpec> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("each perturber must be a Python dict"))?;

    let name: String = match dict.get_item("name")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => format!("perturber_{idx}"),
    };

    let state_obj = dict
        .get_item("initial_state")?
        .or(dict.get_item("state")?)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "perturber '{name}' missing 'initial_state' (or 'state')"
            ))
        })?;
    let state_arr = extract_vec6(&state_obj, "initial_state")?;

    let epoch_mjd_tt: f64 = dict
        .get_item("epoch_mjd_tt")?
        .or(dict.get_item("epoch")?)
        .ok_or_else(|| PyValueError::new_err(format!("perturber '{name}' missing 'epoch_mjd_tt'")))?
        .extract()?;

    let frame = match dict.get_item("frame")? {
        Some(v) if !v.is_none() => parse_frame(&v.extract::<String>()?)?,
        _ => Frame::Ecliptic,
    };

    let initial_mass_solar: f64 = dict
        .get_item("initial_mass_solar")?
        .ok_or_else(|| {
            PyValueError::new_err(format!("perturber '{name}' missing 'initial_mass_solar'"))
        })?
        .extract()?;

    let prior_mass_mean: Option<f64> = match dict.get_item("prior_mass_mean")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let prior_mass_sigma: Option<f64> = match dict.get_item("prior_mass_sigma")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    Ok(JointPerturberSpec {
        name,
        initial_state: CartesianElements::from_vec6(Vec6(state_arr), frame),
        epoch: Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt),
        initial_mass_solar,
        prior_mass_mean,
        prior_mass_sigma,
    })
}

struct ParsedDataset {
    designation: String,
    initial_state: CartesianElements,
    epoch: Epoch,
    observations: ObservationSet,
}

fn parse_joint_dataset(obj: &Bound<'_, PyAny>, idx: usize) -> PyResult<ParsedDataset> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("each dataset must be a Python dict"))?;

    let obs_obj = dict
        .get_item("observations")?
        .or(dict.get_item("obs_dict")?)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "dataset[{idx}] missing 'observations' (or 'obs_dict')"
            ))
        })?;
    let observations = extract_obs_set(&obs_obj)?;

    let designation: String = match dict.get_item("designation")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ if !observations.designation.is_empty() => observations.designation.clone(),
        _ => format!("test_asteroid_{idx}"),
    };

    let state_obj = dict
        .get_item("initial_state")?
        .or(dict.get_item("state")?)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "dataset '{designation}' missing 'initial_state' (or 'state')"
            ))
        })?;
    let state_arr = extract_vec6(&state_obj, "initial_state")?;

    let epoch_mjd_tt: f64 = dict
        .get_item("epoch_mjd_tt")?
        .or(dict.get_item("epoch")?)
        .ok_or_else(|| {
            PyValueError::new_err(format!("dataset '{designation}' missing 'epoch_mjd_tt'"))
        })?
        .extract()?;

    let frame = match dict.get_item("frame")? {
        Some(v) if !v.is_none() => parse_frame(&v.extract::<String>()?)?,
        _ => Frame::Ecliptic,
    };

    Ok(ParsedDataset {
        designation,
        initial_state: CartesianElements::from_vec6(Vec6(state_arr), frame),
        epoch: Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt),
        observations,
    })
}

/// Jointly estimate the masses of `M` massive perturbing asteroids across `K` independent
/// test asteroids using Block-Arrow Schur-Complement Levenberg-Marquardt followed by
/// optional multi-chain parallel profiled Adaptive MCMC (GIL released).
#[pyfunction]
#[pyo3(signature = (
    perturbers,
    datasets,
    max_lm_iterations=20,
    run_mcmc=true,
    n_chains=4,
    n_samples_per_chain=300,
    n_burnin=100,
    seed=42,
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_joint_asteroid_masses<'py>(
    py: Python<'py>,
    perturbers: &Bound<'_, PyAny>,
    datasets: &Bound<'_, PyAny>,
    max_lm_iterations: usize,
    run_mcmc: bool,
    n_chains: usize,
    n_samples_per_chain: usize,
    n_burnin: usize,
    seed: u64,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let pert_objs: Vec<Bound<'_, PyAny>> = perturbers
        .extract()
        .map_err(|_| PyValueError::new_err("perturbers must be a sequence of perturber dicts"))?;
    let data_objs: Vec<Bound<'_, PyAny>> = datasets
        .extract()
        .map_err(|_| PyValueError::new_err("datasets must be a sequence of dataset dicts"))?;

    let mut pert_specs = Vec::with_capacity(pert_objs.len());
    for (i, obj) in pert_objs.iter().enumerate() {
        pert_specs.push(parse_joint_perturber(obj, i)?);
    }

    let mut parsed_datasets = Vec::with_capacity(data_objs.len());
    for (i, obj) in data_objs.iter().enumerate() {
        parsed_datasets.push(parse_joint_dataset(obj, i)?);
    }

    let (ephem, cat, _ast_spk) = resolve_context(ctx);
    let eop = resolve_eop(ctx);
    let cfg = JointMassConfig {
        force_config: ForceConfig::default(),
        max_lm_iterations,
        run_mcmc,
        n_chains,
        n_samples_per_chain,
        n_burnin,
        seed,
        ..JointMassConfig::default()
    };

    let res = py
        .detach(|| {
            let mut rust_datasets = Vec::with_capacity(parsed_datasets.len());
            for d in parsed_datasets {
                let observers = build_observers_for_obs_set_eop(
                    &d.observations,
                    ephem.as_ref(),
                    cat.as_ref(),
                    eop.as_deref(),
                )?;
                rust_datasets.push(JointTestAsteroidDataset {
                    designation: d.designation,
                    initial_state: d.initial_state,
                    epoch: d.epoch,
                    observations: d.observations,
                    observers,
                });
            }
            core_estimate_joint_asteroid_masses(&pert_specs, &rust_datasets, ephem.as_ref(), &cfg)
        })
        .map_err(to_py_err)?;

    let m = res.perturber_names.len();
    let k = res.test_asteroid_states.len();
    let mass_cov_arr = mat_vec_to_pyarray(py, &res.mass_covariance, m)?;
    let mcmc_samples_arr = mat_vec_to_pyarray(py, &res.mcmc_mass_samples, m)?;

    let mut flat_states = Vec::with_capacity(k * 6);
    for st in &res.test_asteroid_states {
        flat_states.extend_from_slice(&st.to_vec6().0);
    }
    let test_states_arr = Array2::from_shape_vec((k, 6), flat_states)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    let dict = PyDict::new(py);
    dict.set_item("perturber_names", res.perturber_names)?;
    dict.set_item("map_masses_solar", res.map_masses_solar.into_pyarray(py))?;
    dict.set_item(
        "map_mass_sigmas_solar",
        res.map_mass_sigmas_solar.into_pyarray(py),
    )?;
    dict.set_item("mass_covariance", mass_cov_arr)?;
    dict.set_item("test_asteroid_states", test_states_arr)?;
    dict.set_item("per_asteroid_chi2", res.per_asteroid_chi2.into_pyarray(py))?;
    dict.set_item("total_chi2", res.total_chi2)?;
    dict.set_item("reduced_chi2", res.reduced_chi2)?;
    dict.set_item("mcmc_mass_samples", mcmc_samples_arr)?;
    dict.set_item("mcmc_mass_means", res.mcmc_mass_means.into_pyarray(py))?;
    dict.set_item("mcmc_mass_stds", res.mcmc_mass_stds.into_pyarray(py))?;
    dict.set_item("r_hat", res.r_hat.into_pyarray(py))?;
    dict.set_item("acceptance_rate", res.acceptance_rate)?;
    Ok(dict)
}
