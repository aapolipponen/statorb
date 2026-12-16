//! Python bindings for `statorb-io`: MPC80, ADES PSV/XML, Gaia CSV, MPCORB, DES orbits,
//! `oorb.conf`, and Veres et al. (2017) astrometric weighting.

use std::collections::BTreeMap;

use numpy::{IntoPyArray, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use statorb_core::constants::ARCSEC_TO_RAD;
use statorb_core::{Epoch, Frame, Orbit, OrbitalElements, TimeScale, Vec3};
use statorb_io::{
    apply_veres2017_weights as core_apply_veres2017_weights, parse_ades_psv as core_parse_ades_psv,
    parse_ades_xml as core_parse_ades_xml, parse_des_orbits as core_parse_des_orbits,
    parse_gaia_csv as core_parse_gaia_csv, parse_mpc80 as core_parse_mpc80,
    parse_mpc80_file as core_parse_mpc80_file, parse_mpcorb as core_parse_mpcorb,
    parse_oorb_conf as core_parse_oorb_conf, write_ades_psv as core_write_ades_psv,
    write_ades_xml as core_write_ades_xml, write_mpc80 as core_write_mpc80, Observation,
    ObservationSet,
};

use crate::to_py_err;

/// Serialize a Rust `ObservationSet` into a structured Python dictionary.
pub(crate) fn obs_set_to_pydict<'py>(
    py: Python<'py>,
    set: &ObservationSet,
) -> PyResult<Bound<'py, PyDict>> {
    let n = set.observations.len();
    let mut epoch_mjd_tt = Vec::with_capacity(n);
    let mut ra_rad = Vec::with_capacity(n);
    let mut dec_rad = Vec::with_capacity(n);
    let mut sigma_ra_rad = Vec::with_capacity(n);
    let mut sigma_dec_rad = Vec::with_capacity(n);
    let mut corr_ra_dec = Vec::with_capacity(n);
    let mut obs_code = Vec::with_capacity(n);
    let mut mag: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut mag_band: Vec<Option<String>> = Vec::with_capacity(n);
    let mut mag_sigma: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut catalog_code: Vec<Option<String>> = Vec::with_capacity(n);
    let mut observer_offset_au: Vec<Option<[f64; 3]>> = Vec::with_capacity(n);
    let mut observer_offset_is_heliocentric = Vec::with_capacity(n);
    let mut active = Vec::with_capacity(n);

    for o in &set.observations {
        epoch_mjd_tt.push(o.epoch.mjd_tt());
        ra_rad.push(o.ra_rad);
        dec_rad.push(o.dec_rad);
        sigma_ra_rad.push(o.sigma_ra_rad);
        sigma_dec_rad.push(o.sigma_dec_rad);
        corr_ra_dec.push(o.corr_ra_dec);
        obs_code.push(o.obs_code.clone());
        mag.push(o.mag);
        mag_band.push(o.mag_band.clone());
        mag_sigma.push(o.mag_sigma);
        catalog_code.push(o.catalog_code.clone());
        observer_offset_au.push(o.observer_offset_au.map(|v| v.0));
        observer_offset_is_heliocentric.push(o.observer_offset_is_heliocentric);
        active.push(o.active);
    }

    let dict = PyDict::new(py);
    dict.set_item("designation", &set.designation)?;
    dict.set_item("epoch_mjd_tt", epoch_mjd_tt.into_pyarray(py))?;
    dict.set_item("ra_rad", ra_rad.into_pyarray(py))?;
    dict.set_item("dec_rad", dec_rad.into_pyarray(py))?;
    dict.set_item("sigma_ra_rad", sigma_ra_rad.into_pyarray(py))?;
    dict.set_item("sigma_dec_rad", sigma_dec_rad.into_pyarray(py))?;
    dict.set_item("corr_ra_dec", corr_ra_dec.into_pyarray(py))?;
    dict.set_item("obs_code", obs_code)?;
    dict.set_item("mag", mag)?;
    dict.set_item("mag_band", mag_band)?;
    dict.set_item("mag_sigma", mag_sigma)?;
    dict.set_item("catalog_code", catalog_code)?;
    dict.set_item("observer_offset_au", observer_offset_au)?;
    dict.set_item(
        "observer_offset_is_heliocentric",
        observer_offset_is_heliocentric,
    )?;
    dict.set_item("active", active.into_pyarray(py))?;
    Ok(dict)
}

fn extract_f64_seq(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    let val = dict
        .get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("obs_dict missing required key '{key}'")))?;
    if let Ok(arr) = val.extract::<PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    val.extract::<Vec<f64>>()
        .map_err(|_| PyValueError::new_err(format!("obs_dict['{key}'] must be a 1D float array")))
}

fn extract_opt_f64_seq(
    dict: &Bound<'_, PyDict>,
    key: &str,
    n: usize,
    default_val: f64,
) -> PyResult<Vec<f64>> {
    match dict.get_item(key)? {
        None => Ok(vec![default_val; n]),
        Some(val) if val.is_none() => Ok(vec![default_val; n]),
        Some(val) => {
            if let Ok(s) = val.extract::<f64>() {
                return Ok(vec![s; n]);
            }
            if let Ok(arr) = val.extract::<PyReadonlyArray1<'_, f64>>() {
                let v: Vec<f64> = arr.as_array().iter().copied().collect();
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "obs_dict['{key}'] length {} != {n}",
                        v.len()
                    )));
                }
                return Ok(v);
            }
            let v: Vec<f64> = val.extract().map_err(|_| {
                PyValueError::new_err(format!("obs_dict['{key}'] must be float or 1D array"))
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['{key}'] length {} != {n}",
                    v.len()
                )));
            }
            Ok(v)
        }
    }
}

fn extract_opt_bool_seq(
    dict: &Bound<'_, PyDict>,
    key: &str,
    n: usize,
    default_val: bool,
) -> PyResult<Vec<bool>> {
    match dict.get_item(key)? {
        None => Ok(vec![default_val; n]),
        Some(val) if val.is_none() => Ok(vec![default_val; n]),
        Some(val) => {
            if let Ok(arr) = val.extract::<PyReadonlyArray1<'_, bool>>() {
                let v: Vec<bool> = arr.as_array().iter().copied().collect();
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "obs_dict['{key}'] length {} != {n}",
                        v.len()
                    )));
                }
                return Ok(v);
            }
            let v: Vec<bool> = val.extract().map_err(|_| {
                PyValueError::new_err(format!("obs_dict['{key}'] must be a sequence of bool"))
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['{key}'] length {} != {n}",
                    v.len()
                )));
            }
            Ok(v)
        }
    }
}

/// Deserialize a Python `obs_dict` into a Rust `ObservationSet`.
pub(crate) fn pydict_to_obs_set(obj: &Bound<'_, PyAny>) -> PyResult<ObservationSet> {
    let dict = obj
        .cast::<PyDict>()
        .map_err(|_| PyValueError::new_err("obs_dict must be a Python dict"))?;

    let designation: String = match dict.get_item("designation")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => String::new(),
    };

    let epochs = extract_f64_seq(dict, "epoch_mjd_tt")?;
    let n = epochs.len();
    let ras = extract_f64_seq(dict, "ra_rad")?;
    let decs = extract_f64_seq(dict, "dec_rad")?;
    if ras.len() != n || decs.len() != n {
        return Err(PyValueError::new_err(
            "obs_dict epoch_mjd_tt, ra_rad, and dec_rad must have equal length",
        ));
    }

    let sigma_ras = extract_opt_f64_seq(dict, "sigma_ra_rad", n, 1.0 * ARCSEC_TO_RAD)?;
    let sigma_decs = extract_opt_f64_seq(dict, "sigma_dec_rad", n, 1.0 * ARCSEC_TO_RAD)?;
    let corrs = extract_opt_f64_seq(dict, "corr_ra_dec", n, 0.0)?;
    let actives = extract_opt_bool_seq(dict, "active", n, true)?;

    let obs_codes: Vec<String> = match dict.get_item("obs_code")? {
        None => vec!["500".to_string(); n],
        Some(val) if val.is_none() => vec!["500".to_string(); n],
        Some(val) => {
            if let Ok(single) = val.extract::<String>() {
                vec![single; n]
            } else {
                let v: Vec<String> = val.extract().map_err(|_| {
                    PyValueError::new_err("obs_dict['obs_code'] must be str or list[str]")
                })?;
                if v.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "obs_dict['obs_code'] length {} != {n}",
                        v.len()
                    )));
                }
                v
            }
        }
    };

    let mags: Vec<Option<f64>> = match dict.get_item("mag")? {
        None => vec![None; n],
        Some(val) if val.is_none() => vec![None; n],
        Some(val) => {
            let v: Vec<Option<f64>> = val.extract().map_err(|_| {
                PyValueError::new_err("obs_dict['mag'] must be a list of float or None")
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['mag'] length {} != {n}",
                    v.len()
                )));
            }
            v
        }
    };

    let mag_bands: Vec<Option<String>> = match dict.get_item("mag_band")? {
        None => vec![None; n],
        Some(val) if val.is_none() => vec![None; n],
        Some(val) => {
            let v: Vec<Option<String>> = val.extract().map_err(|_| {
                PyValueError::new_err("obs_dict['mag_band'] must be a list of str or None")
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['mag_band'] length {} != {n}",
                    v.len()
                )));
            }
            v
        }
    };

    let mag_sigmas: Vec<Option<f64>> = match dict.get_item("mag_sigma")? {
        None => vec![None; n],
        Some(val) if val.is_none() => vec![None; n],
        Some(val) => {
            let v: Vec<Option<f64>> = val.extract().map_err(|_| {
                PyValueError::new_err("obs_dict['mag_sigma'] must be a list of float or None")
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['mag_sigma'] length {} != {n}",
                    v.len()
                )));
            }
            v
        }
    };

    let catalog_codes: Vec<Option<String>> = match dict.get_item("catalog_code")? {
        None => vec![None; n],
        Some(val) if val.is_none() => vec![None; n],
        Some(val) => {
            let v: Vec<Option<String>> = val.extract().map_err(|_| {
                PyValueError::new_err("obs_dict['catalog_code'] must be a list of str or None")
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['catalog_code'] length {} != {n}",
                    v.len()
                )));
            }
            v
        }
    };

    let offsets: Vec<Option<Vec3>> = match dict.get_item("observer_offset_au")? {
        None => vec![None; n],
        Some(val) if val.is_none() => vec![None; n],
        Some(val) => {
            let v: Vec<Option<[f64; 3]>> = val.extract().map_err(|_| {
                PyValueError::new_err(
                    "obs_dict['observer_offset_au'] must be a list of [x, y, z] or None",
                )
            })?;
            if v.len() != n {
                return Err(PyValueError::new_err(format!(
                    "obs_dict['observer_offset_au'] length {} != {n}",
                    v.len()
                )));
            }
            v.into_iter().map(|opt| opt.map(Vec3)).collect()
        }
    };

    let offset_helio = extract_opt_bool_seq(dict, "observer_offset_is_heliocentric", n, false)?;

    let mut observations = Vec::with_capacity(n);
    for i in 0..n {
        observations.push(Observation {
            designation: designation.clone(),
            epoch: Epoch::from_mjd(epochs[i], TimeScale::Tt),
            ra_rad: ras[i],
            dec_rad: decs[i],
            sigma_ra_rad: sigma_ras[i],
            sigma_dec_rad: sigma_decs[i],
            corr_ra_dec: corrs[i],
            mag: mags[i],
            mag_band: mag_bands[i].clone(),
            mag_sigma: mag_sigmas[i],
            obs_code: obs_codes[i].clone(),
            catalog_code: catalog_codes[i].clone(),
            observer_offset_au: offsets[i],
            observer_offset_is_heliocentric: offset_helio[i],
            active: actives[i],
        });
    }

    Ok(ObservationSet {
        designation,
        observations,
    })
}

fn obs_sets_to_pylist<'py>(
    py: Python<'py>,
    sets: &[ObservationSet],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for s in sets {
        list.append(obs_set_to_pydict(py, s)?)?;
    }
    Ok(list)
}

fn orbit_to_pydict<'py>(py: Python<'py>, orb: &Orbit) -> PyResult<Bound<'py, PyDict>> {
    let (elem_type, elems, frame) = match &orb.elements {
        OrbitalElements::Cartesian(c) => (
            "cartesian",
            c.to_vec6().0,
            match c.frame {
                Frame::Ecliptic => "ecliptic",
                Frame::Equatorial => "equatorial",
            },
        ),
        OrbitalElements::Keplerian(k) => ("keplerian", k.to_vec6().0, "ecliptic"),
        OrbitalElements::Cometary(c) => ("cometary", c.to_vec6().0, "ecliptic"),
        OrbitalElements::Equinoctial(eq) => ("equinoctial", eq.to_vec6().0, "ecliptic"),
        OrbitalElements::Delaunay(d) => ("delaunay", d.to_vec6().0, "ecliptic"),
        OrbitalElements::Poincare(p) => ("poincare", p.to_vec6().0, "ecliptic"),
    };

    let dict = PyDict::new(py);
    dict.set_item("id", &orb.id)?;
    dict.set_item("epoch_mjd_tt", orb.epoch.mjd_tt())?;
    dict.set_item("element_type", elem_type)?;
    dict.set_item("elements", elems.to_vec().into_pyarray(py))?;
    dict.set_item("frame", frame)?;
    dict.set_item("abs_mag_h", orb.abs_mag_h)?;
    dict.set_item("slope_g", orb.slope_g)?;
    Ok(dict)
}

fn orbits_to_pylist<'py>(py: Python<'py>, orbits: &[Orbit]) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for orb in orbits {
        list.append(orbit_to_pydict(py, orb)?)?;
    }
    Ok(list)
}

#[pyfunction]
pub(crate) fn parse_mpc80<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let sets = core_parse_mpc80(text).map_err(to_py_err)?;
    obs_sets_to_pylist(py, &sets)
}

#[pyfunction]
pub(crate) fn parse_mpc80_file<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyList>> {
    let sets = core_parse_mpc80_file(path).map_err(to_py_err)?;
    obs_sets_to_pylist(py, &sets)
}

#[pyfunction]
pub(crate) fn write_mpc80(obs_dict: &Bound<'_, PyAny>) -> PyResult<String> {
    let set = pydict_to_obs_set(obs_dict)?;
    Ok(core_write_mpc80(&set))
}

#[pyfunction]
pub(crate) fn parse_ades_psv<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let sets = core_parse_ades_psv(text).map_err(to_py_err)?;
    obs_sets_to_pylist(py, &sets)
}

#[pyfunction]
pub(crate) fn write_ades_psv(obs_dict: &Bound<'_, PyAny>) -> PyResult<String> {
    let set = pydict_to_obs_set(obs_dict)?;
    Ok(core_write_ades_psv(&set))
}

#[pyfunction]
pub(crate) fn parse_ades_xml<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let sets = core_parse_ades_xml(text).map_err(to_py_err)?;
    obs_sets_to_pylist(py, &sets)
}

#[pyfunction]
pub(crate) fn write_ades_xml(obs_dict: &Bound<'_, PyAny>) -> PyResult<String> {
    let set = pydict_to_obs_set(obs_dict)?;
    Ok(core_write_ades_xml(&set))
}

#[pyfunction]
pub(crate) fn parse_gaia_csv<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let sets = core_parse_gaia_csv(text).map_err(to_py_err)?;
    obs_sets_to_pylist(py, &sets)
}

#[pyfunction]
pub(crate) fn parse_mpcorb<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let orbits = core_parse_mpcorb(text).map_err(to_py_err)?;
    orbits_to_pylist(py, &orbits)
}

#[pyfunction]
pub(crate) fn parse_des_orbits<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyList>> {
    let orbits = core_parse_des_orbits(text).map_err(to_py_err)?;
    orbits_to_pylist(py, &orbits)
}

#[pyfunction]
pub(crate) fn parse_oorb_conf(text: &str) -> BTreeMap<String, String> {
    core_parse_oorb_conf(text)
}

#[pyfunction]
pub(crate) fn apply_veres2017_weights<'py>(
    py: Python<'py>,
    obs_dict: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut set = pydict_to_obs_set(obs_dict)?;
    core_apply_veres2017_weights(&mut set);
    obs_set_to_pydict(py, &set)
}
