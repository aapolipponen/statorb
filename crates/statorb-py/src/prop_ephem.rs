//! GIL-releasing, Rayon-parallel propagation, topocentric ephemeris, and sky-plane covariance bindings.

use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use statorb_core::constants::{GM_SUN, INV_C_DAY_AU};
use statorb_core::elements::transform_covariance;
use statorb_core::{CartesianElements, Epoch, Frame, Mat6, TimeScale, Vec6};
use statorb_ephem::{
    compute_ephemeris_barycentric, observer_heliocentric_state, project_covariance_to_sky,
    EphemerisCovariance, EphemerisPoint, ObserverState,
};

use crate::{
    extract_f64_vec_or_scalar, extract_nx6, parse_dyn_model, parse_frame, parse_integrator,
    resolve_context, to_py_err, with_propagator, EphemerisContext,
};

type PropagateBatchOut<'py> = (Bound<'py, PyArray2<f64>>, Option<Bound<'py, PyArray3<f64>>>);
type EphemFullBatchData = (Vec<EphemerisPoint>, Vec<[f64; 6]>, Vec<[f64; 3]>);
type PerOrbitEphemFull = Vec<Vec<(EphemerisPoint, [f64; 6])>>;

/// Propagate a batch of `(N, 6)` Cartesian states to `to_epoch_tt` in parallel (GIL released).
///
/// Returns `(states_nx6, stms_nx6x6)` if `with_stm=True`, else `(states_nx6, None)`.
#[pyfunction]
#[pyo3(signature = (
    states_nx6,
    from_epochs_tt,
    to_epoch_tt,
    dyn_model="N",
    integrator="ias15",
    relativity=true,
    with_stm=false,
    frame="ecliptic",
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn propagate_batch<'py>(
    py: Python<'py>,
    states_nx6: PyReadonlyArray2<'_, f64>,
    from_epochs_tt: &Bound<'_, PyAny>,
    to_epoch_tt: f64,
    dyn_model: &str,
    integrator: &str,
    relativity: bool,
    with_stm: bool,
    frame: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<PropagateBatchOut<'py>> {
    let rows = extract_nx6(states_nx6, "states_nx6")?;
    let n = rows.len();
    let from_epochs = extract_f64_vec_or_scalar(from_epochs_tt, n, "from_epochs_tt")?;
    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let fr = parse_frame(frame)?;
    let (ephem, _cat, ast_spk) = resolve_context(ctx);
    let to_ep = Epoch::from_mjd(to_epoch_tt, TimeScale::Tt);

    if with_stm {
        let res: statorb_core::Result<Vec<(CartesianElements, Mat6)>> = py.detach(|| {
            with_propagator(
                dyn_kind,
                int_kind,
                relativity,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    rows.par_iter()
                        .zip(from_epochs.par_iter())
                        .map(|(&s, &from_mjd)| {
                            let st = CartesianElements::from_vec6(Vec6(s), fr);
                            let from_ep = Epoch::from_mjd(from_mjd, TimeScale::Tt);
                            if (to_ep.sub_days(from_ep)).abs() < 1e-15 {
                                Ok((st, Mat6::IDENTITY))
                            } else {
                                prop.propagate_with_stm(&st, from_ep, to_ep)
                            }
                        })
                        .collect()
                },
            )
        });
        let pairs = res.map_err(to_py_err)?;
        let mut flat_states = Vec::with_capacity(n * 6);
        let mut flat_stms = Vec::with_capacity(n * 36);
        for (st, phi) in pairs {
            flat_states.extend_from_slice(&st.to_vec6().0);
            for row in &phi.0 {
                flat_stms.extend_from_slice(row);
            }
        }
        let states_arr = Array2::from_shape_vec((n, 6), flat_states)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py);
        let stms_arr = Array3::from_shape_vec((n, 6, 6), flat_stms)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((states_arr, Some(stms_arr)))
    } else {
        let res: statorb_core::Result<Vec<CartesianElements>> = py.detach(|| {
            with_propagator(
                dyn_kind,
                int_kind,
                relativity,
                fr,
                ephem.as_ref(),
                ast_spk.as_deref(),
                |prop| {
                    rows.par_iter()
                        .zip(from_epochs.par_iter())
                        .map(|(&s, &from_mjd)| {
                            let st = CartesianElements::from_vec6(Vec6(s), fr);
                            let from_ep = Epoch::from_mjd(from_mjd, TimeScale::Tt);
                            if (to_ep.sub_days(from_ep)).abs() < 1e-15 {
                                Ok(st)
                            } else {
                                prop.propagate_state(&st, from_ep, to_ep)
                            }
                        })
                        .collect()
                },
            )
        });
        let states_out = res.map_err(to_py_err)?;
        let mut flat_states = Vec::with_capacity(n * 6);
        for st in states_out {
            flat_states.extend_from_slice(&st.to_vec6().0);
        }
        let states_arr = Array2::from_shape_vec((n, 6), flat_states)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py);
        Ok((states_arr, None))
    }
}

fn build_ephem_dict<'py>(
    py: Python<'py>,
    n: usize,
    m: usize,
    points: &[EphemerisPoint],
) -> PyResult<Bound<'py, PyDict>> {
    let total = n * m;
    let mut ra = Vec::with_capacity(total);
    let mut dec = Vec::with_capacity(total);
    let mut dra = Vec::with_capacity(total);
    let mut ddec = Vec::with_capacity(total);
    let mut delta = Vec::with_capacity(total);
    let mut r_helio = Vec::with_capacity(total);
    let mut phase = Vec::with_capacity(total);
    let mut elong = Vec::with_capacity(total);
    let mut v_mag = Vec::with_capacity(total);
    let mut lt = Vec::with_capacity(total);

    for p in points {
        ra.push(p.ra_rad);
        dec.push(p.dec_rad);
        dra.push(p.dra_dt_rad_day);
        ddec.push(p.ddec_dt_rad_day);
        delta.push(p.delta_au);
        r_helio.push(p.r_helio_au);
        phase.push(p.phase_angle_rad);
        elong.push(p.solar_elongation_rad);
        v_mag.push(p.v_mag);
        lt.push(p.light_time_days);
    }

    let mk = |v: Vec<f64>| -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(Array2::from_shape_vec((n, m), v)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py))
    };

    let dict = PyDict::new(py);
    dict.set_item("ra_rad", mk(ra)?)?;
    dict.set_item("dec_rad", mk(dec)?)?;
    dict.set_item("dra_dt_rad_day", mk(dra)?)?;
    dict.set_item("ddec_dt_rad_day", mk(ddec)?)?;
    dict.set_item("delta_au", mk(delta)?)?;
    dict.set_item("r_helio_au", mk(r_helio)?)?;
    dict.set_item("phase_angle_rad", mk(phase)?)?;
    dict.set_item("solar_elongation_rad", mk(elong)?)?;
    dict.set_item("v_mag", mk(v_mag)?)?;
    dict.set_item("light_time_days", mk(lt)?)?;
    Ok(dict)
}

fn extract_obs_epochs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(val) = obj.extract::<f64>() {
        return Ok(vec![val]);
    }
    if let Ok(arr) = obj.extract::<numpy::PyReadonlyArray1<'_, f64>>() {
        return Ok(arr.as_array().iter().copied().collect());
    }
    obj.extract::<Vec<f64>>()
        .map_err(|_| PyValueError::new_err("obs_epochs_tt must be a float or 1D array/sequence"))
}

/// Compute topocentric ephemerides for `N` orbits across `M` epochs in parallel (GIL released).
#[pyfunction]
#[pyo3(signature = (
    states_nx6,
    state_epochs_tt,
    h_mags,
    g_slopes,
    obs_epochs_tt,
    obs_code,
    dyn_model="N",
    integrator="ias15",
    frame="ecliptic",
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ephemeris_batch<'py>(
    py: Python<'py>,
    states_nx6: PyReadonlyArray2<'_, f64>,
    state_epochs_tt: &Bound<'_, PyAny>,
    h_mags: &Bound<'_, PyAny>,
    g_slopes: &Bound<'_, PyAny>,
    obs_epochs_tt: &Bound<'_, PyAny>,
    obs_code: &str,
    dyn_model: &str,
    integrator: &str,
    frame: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = extract_nx6(states_nx6, "states_nx6")?;
    let n = rows.len();
    let state_epochs = extract_f64_vec_or_scalar(state_epochs_tt, n, "state_epochs_tt")?;
    let hs = extract_f64_vec_or_scalar(h_mags, n, "h_mags")?;
    let gs = extract_f64_vec_or_scalar(g_slopes, n, "g_slopes")?;
    let obs_epochs = extract_obs_epochs(obs_epochs_tt)?;
    let m = obs_epochs.len();

    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let site = cat.get(obs_code.trim()).map_err(to_py_err)?.clone();

    let points: statorb_core::Result<Vec<EphemerisPoint>> = py.detach(|| {
        // Precompute observer states at every observation epoch.
        let observers: Vec<ObserverState> = obs_epochs
            .iter()
            .map(|&mjd| {
                let ep = Epoch::from_mjd(mjd, TimeScale::Tt);
                observer_heliocentric_state(&site, ep, ephem.as_ref(), fr)
            })
            .collect::<statorb_core::Result<_>>()?;

        // Sort observation indices chronologically for efficient sequential stepping per orbit.
        let mut sorted_idx: Vec<usize> = (0..m).collect();
        sorted_idx.sort_by(|&a, &b| obs_epochs[a].total_cmp(&obs_epochs[b]));

        with_propagator(
            dyn_kind,
            int_kind,
            true,
            fr,
            ephem.as_ref(),
            ast_spk.as_deref(),
            |prop| {
                let per_orbit: statorb_core::Result<Vec<Vec<EphemerisPoint>>> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let st0 = CartesianElements::from_vec6(Vec6(rows[i]), fr);
                        let ep0 = Epoch::from_mjd(state_epochs[i], TimeScale::Tt);
                        let mut orbit_pts = vec![
                            EphemerisPoint {
                                epoch: Epoch::J2000,
                                ra_rad: 0.0,
                                dec_rad: 0.0,
                                dra_dt_rad_day: 0.0,
                                ddec_dt_rad_day: 0.0,
                                delta_au: 0.0,
                                r_helio_au: 0.0,
                                phase_angle_rad: 0.0,
                                solar_elongation_rad: 0.0,
                                v_mag: 0.0,
                                light_time_days: 0.0,
                            };
                            m
                        ];

                        let mut cur_st = st0;
                        let mut cur_ep = ep0;
                        for &j in &sorted_idx {
                            let obs = &observers[j];
                            let target_at_obs = if (obs.epoch.sub_days(cur_ep)).abs() < 1e-15 {
                                cur_st
                            } else {
                                prop.propagate_state(&cur_st, cur_ep, obs.epoch)?
                            };
                            cur_st = target_at_obs;
                            cur_ep = obs.epoch;

                            let pt = compute_ephemeris_barycentric(
                                obs.epoch,
                                obs,
                                hs[i],
                                gs[i],
                                ephem.as_ref(),
                                |t_emit| {
                                    if (t_emit.sub_days(cur_ep)).abs() < 1e-15 {
                                        Ok(cur_st.to_vec6())
                                    } else {
                                        Ok(prop.propagate_state(&cur_st, cur_ep, t_emit)?.to_vec6())
                                    }
                                },
                                false,
                                false,
                            )?;
                            orbit_pts[j] = pt;
                        }
                        Ok(orbit_pts)
                    })
                    .collect();

                let nested = per_orbit?;
                let mut flat = Vec::with_capacity(n * m);
                for row in nested {
                    flat.extend(row);
                }
                Ok(flat)
            },
        )
    });

    let pts = points.map_err(to_py_err)?;
    build_ephem_dict(py, n, m, &pts)
}

/// Extended ephemeris batch returning standard ephemeris keys plus light-time-corrected
/// heliocentric ecliptic object states `(N, M, 6)` and heliocentric ecliptic observer
/// positions `(M, 3)` for full legacy `pyoorb.statorb_ephemeris_full` compatibility.
#[pyfunction]
#[pyo3(signature = (
    states_nx6,
    state_epochs_tt,
    h_mags,
    g_slopes,
    obs_epochs_tt,
    obs_code,
    dyn_model="N",
    integrator="ias15",
    frame="ecliptic",
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ephemeris_full_batch<'py>(
    py: Python<'py>,
    states_nx6: PyReadonlyArray2<'_, f64>,
    state_epochs_tt: &Bound<'_, PyAny>,
    h_mags: &Bound<'_, PyAny>,
    g_slopes: &Bound<'_, PyAny>,
    obs_epochs_tt: &Bound<'_, PyAny>,
    obs_code: &str,
    dyn_model: &str,
    integrator: &str,
    frame: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = extract_nx6(states_nx6, "states_nx6")?;
    let n = rows.len();
    let state_epochs = extract_f64_vec_or_scalar(state_epochs_tt, n, "state_epochs_tt")?;
    let hs = extract_f64_vec_or_scalar(h_mags, n, "h_mags")?;
    let gs = extract_f64_vec_or_scalar(g_slopes, n, "g_slopes")?;
    let obs_epochs = extract_obs_epochs(obs_epochs_tt)?;
    let m = obs_epochs.len();

    let dyn_kind = parse_dyn_model(dyn_model)?;
    let int_kind = parse_integrator(integrator)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let site = cat.get(obs_code.trim()).map_err(to_py_err)?.clone();

    let res: statorb_core::Result<EphemFullBatchData> = py.detach(|| {
        let observers: Vec<ObserverState> = obs_epochs
            .iter()
            .map(|&mjd| {
                let ep = Epoch::from_mjd(mjd, TimeScale::Tt);
                observer_heliocentric_state(&site, ep, ephem.as_ref(), fr)
            })
            .collect::<statorb_core::Result<_>>()?;

        let obs_ecl_pos: Vec<[f64; 3]> = observers
            .iter()
            .map(|o| Frame::rotate_vec3(o.pos_helio, o.frame, Frame::Ecliptic).0)
            .collect();

        let mut sorted_idx: Vec<usize> = (0..m).collect();
        sorted_idx.sort_by(|&a, &b| obs_epochs[a].total_cmp(&obs_epochs[b]));

        with_propagator(
            dyn_kind,
            int_kind,
            true,
            fr,
            ephem.as_ref(),
            ast_spk.as_deref(),
            |prop| {
                let per_orbit: statorb_core::Result<PerOrbitEphemFull> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let st0 = CartesianElements::from_vec6(Vec6(rows[i]), fr);
                        let ep0 = Epoch::from_mjd(state_epochs[i], TimeScale::Tt);
                        let mut orbit_out = vec![
                            (
                                EphemerisPoint {
                                    epoch: Epoch::J2000,
                                    ra_rad: 0.0,
                                    dec_rad: 0.0,
                                    dra_dt_rad_day: 0.0,
                                    ddec_dt_rad_day: 0.0,
                                    delta_au: 0.0,
                                    r_helio_au: 0.0,
                                    phase_angle_rad: 0.0,
                                    solar_elongation_rad: 0.0,
                                    v_mag: 0.0,
                                    light_time_days: 0.0,
                                },
                                [0.0; 6],
                            );
                            m
                        ];

                        let mut cur_st = st0;
                        let mut cur_ep = ep0;
                        for &j in &sorted_idx {
                            let obs = &observers[j];
                            let target_at_obs = if (obs.epoch.sub_days(cur_ep)).abs() < 1e-15 {
                                cur_st
                            } else {
                                prop.propagate_state(&cur_st, cur_ep, obs.epoch)?
                            };
                            cur_st = target_at_obs;
                            cur_ep = obs.epoch;

                            let pt = compute_ephemeris_barycentric(
                                obs.epoch,
                                obs,
                                hs[i],
                                gs[i],
                                ephem.as_ref(),
                                |t_emit| {
                                    if (t_emit.sub_days(cur_ep)).abs() < 1e-15 {
                                        Ok(cur_st.to_vec6())
                                    } else {
                                        Ok(prop.propagate_state(&cur_st, cur_ep, t_emit)?.to_vec6())
                                    }
                                },
                                false,
                                false,
                            )?;
                            let t_emit = obs.epoch.add_days(-pt.light_time_days);
                            let lt_st = if (t_emit.sub_days(cur_ep)).abs() < 1e-15 {
                                cur_st
                            } else {
                                prop.propagate_state(&cur_st, cur_ep, t_emit)?
                            };
                            let lt_ecl = lt_st.in_frame(Frame::Ecliptic).to_vec6().0;
                            orbit_out[j] = (pt, lt_ecl);
                        }
                        Ok(orbit_out)
                    })
                    .collect();

                let nested = per_orbit?;
                let mut pts = Vec::with_capacity(n * m);
                let mut obj_states = Vec::with_capacity(n * m);
                for row in nested {
                    for (pt, st) in row {
                        pts.push(pt);
                        obj_states.push(st);
                    }
                }
                Ok((pts, obj_states, obs_ecl_pos))
            },
        )
    });

    let (pts, obj_states, obs_ecl_pos) = res.map_err(to_py_err)?;
    let dict = build_ephem_dict(py, n, m, &pts)?;

    let mut flat_obj = Vec::with_capacity(n * m * 6);
    for s in obj_states {
        flat_obj.extend_from_slice(&s);
    }
    let obj_arr = Array3::from_shape_vec((n, m, 6), flat_obj)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);
    let mut flat_obs = Vec::with_capacity(m * 3);
    for p in obs_ecl_pos {
        flat_obs.extend_from_slice(&p);
    }
    let obs_arr = Array2::from_shape_vec((m, 3), flat_obs)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
        .into_pyarray(py);

    dict.set_item("target_state_ecl", obj_arr)?;
    dict.set_item("observer_pos_ecl", obs_arr)?;
    Ok(dict)
}

/// Compute topocentric ephemerides and 2x2 sky-plane covariance ellipses for `N` orbits across `M` epochs.
#[pyfunction]
#[pyo3(signature = (
    states_nx6,
    covariances_nx6x6,
    state_epochs_tt,
    h_mags,
    g_slopes,
    obs_epochs_tt,
    obs_code,
    dyn_model="N",
    frame="ecliptic",
    ctx=None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ephemeris_covariance_batch<'py>(
    py: Python<'py>,
    states_nx6: PyReadonlyArray2<'_, f64>,
    covariances_nx6x6: PyReadonlyArray3<'_, f64>,
    state_epochs_tt: &Bound<'_, PyAny>,
    h_mags: &Bound<'_, PyAny>,
    g_slopes: &Bound<'_, PyAny>,
    obs_epochs_tt: &Bound<'_, PyAny>,
    obs_code: &str,
    dyn_model: &str,
    frame: &str,
    ctx: Option<&EphemerisContext>,
) -> PyResult<Bound<'py, PyDict>> {
    let rows = extract_nx6(states_nx6, "states_nx6")?;
    let n = rows.len();

    let cov_view = covariances_nx6x6.as_array();
    if cov_view.shape() != [n, 6, 6] {
        return Err(PyValueError::new_err(format!(
            "covariances_nx6x6 must have shape ({n}, 6, 6), got {:?}",
            cov_view.shape()
        )));
    }
    let mut covs = Vec::with_capacity(n);
    for i in 0..n {
        let mut m6 = [[0.0; 6]; 6];
        for r in 0..6 {
            for c in 0..6 {
                m6[r][c] = cov_view[[i, r, c]];
            }
        }
        covs.push(Mat6(m6));
    }

    let state_epochs = extract_f64_vec_or_scalar(state_epochs_tt, n, "state_epochs_tt")?;
    let hs = extract_f64_vec_or_scalar(h_mags, n, "h_mags")?;
    let gs = extract_f64_vec_or_scalar(g_slopes, n, "g_slopes")?;
    let obs_epochs = extract_obs_epochs(obs_epochs_tt)?;
    let m = obs_epochs.len();

    let dyn_kind = parse_dyn_model(dyn_model)?;
    let fr = parse_frame(frame)?;
    let (ephem, cat, ast_spk) = resolve_context(ctx);
    let site = cat.get(obs_code.trim()).map_err(to_py_err)?.clone();

    let results: statorb_core::Result<Vec<EphemerisCovariance>> = py.detach(|| {
        let observers: Vec<ObserverState> = obs_epochs
            .iter()
            .map(|&mjd| {
                let ep = Epoch::from_mjd(mjd, TimeScale::Tt);
                observer_heliocentric_state(&site, ep, ephem.as_ref(), fr)
            })
            .collect::<statorb_core::Result<_>>()?;

        let rot_to_eq = Frame::state_rotation_mat(fr, Frame::Equatorial);

        with_propagator(
            dyn_kind,
            crate::IntegratorKind::Ias15,
            true,
            fr,
            ephem.as_ref(),
            ast_spk.as_deref(),
            |prop| {
                let per_orbit: statorb_core::Result<Vec<Vec<EphemerisCovariance>>> = (0..n)
                    .into_par_iter()
                    .map(|i| {
                        let st0 = CartesianElements::from_vec6(Vec6(rows[i]), fr);
                        let ep0 = Epoch::from_mjd(state_epochs[i], TimeScale::Tt);
                        let p0 = covs[i];
                        let mut out = Vec::with_capacity(m);

                        for obs in &observers {
                            let (st_obs, stm) = if (obs.epoch.sub_days(ep0)).abs() < 1e-15 {
                                (st0, Mat6::IDENTITY)
                            } else {
                                prop.propagate_with_stm(&st0, ep0, obs.epoch)?
                            };
                            let p_obs_fr = transform_covariance(&p0, &stm);
                            let p_obs_eq = if fr == Frame::Equatorial {
                                p_obs_fr
                            } else {
                                transform_covariance(&p_obs_fr, &rot_to_eq)
                            };

                            let pt = compute_ephemeris_barycentric(
                                obs.epoch,
                                obs,
                                hs[i],
                                gs[i],
                                ephem.as_ref(),
                                |t_emit| {
                                    if (t_emit.sub_days(obs.epoch)).abs() < 1e-15 {
                                        Ok(st_obs.to_vec6())
                                    } else {
                                        Ok(prop
                                            .propagate_state(&st_obs, obs.epoch, t_emit)?
                                            .to_vec6())
                                    }
                                },
                                false,
                                false,
                            )?;

                            let st_lt = if pt.light_time_days > 0.0 {
                                prop.propagate_state(
                                    &st_obs,
                                    obs.epoch,
                                    obs.epoch.add_days(-pt.light_time_days),
                                )?
                            } else {
                                st_obs
                            };
                            let st_lt_eq = st_lt.in_frame(Frame::Equatorial);
                            let st_obs_eq = st_obs.in_frame(Frame::Equatorial);
                            let obs_pos_eq =
                                Frame::rotate_vec3(obs.pos_helio, obs.frame, Frame::Equatorial);
                            let rel_pos_eq = st_lt_eq.pos - obs_pos_eq;
                            // Velocity at observation epoch for light-time feedback Jacobian
                            let _ = (GM_SUN, INV_C_DAY_AU);
                            let cov_sky = project_covariance_to_sky(
                                &pt,
                                rel_pos_eq,
                                st_obs_eq.vel,
                                p_obs_eq,
                            )?;
                            out.push(cov_sky);
                        }
                        Ok(out)
                    })
                    .collect();

                let nested = per_orbit?;
                let mut flat = Vec::with_capacity(n * m);
                for row in nested {
                    flat.extend(row);
                }
                Ok(flat)
            },
        )
    });

    let covs_out = results.map_err(to_py_err)?;
    let pts: Vec<EphemerisPoint> = covs_out.iter().map(|c| c.point).collect();
    let dict = build_ephem_dict(py, n, m, &pts)?;

    let total = n * m;
    let mut sig_ra = Vec::with_capacity(total);
    let mut sig_dec = Vec::with_capacity(total);
    let mut corr = Vec::with_capacity(total);
    let mut smaa = Vec::with_capacity(total);
    let mut smia = Vec::with_capacity(total);
    let mut pa = Vec::with_capacity(total);

    for c in &covs_out {
        sig_ra.push(c.sigma_ra_cos_dec_rad);
        sig_dec.push(c.sigma_dec_rad);
        corr.push(c.corr_ra_dec);
        smaa.push(c.semi_major_rad);
        smia.push(c.semi_minor_rad);
        pa.push(c.pos_angle_rad);
    }

    let mk = |v: Vec<f64>| -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(Array2::from_shape_vec((n, m), v)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
            .into_pyarray(py))
    };

    dict.set_item("sigma_ra_cos_dec_rad", mk(sig_ra)?)?;
    dict.set_item("sigma_dec_rad", mk(sig_dec)?)?;
    dict.set_item("corr_ra_dec", mk(corr)?)?;
    dict.set_item("semi_major_rad", mk(smaa)?)?;
    dict.set_item("semi_minor_rad", mk(smia)?)?;
    dict.set_item("pos_angle_rad", mk(pa)?)?;
    Ok(dict)
}
