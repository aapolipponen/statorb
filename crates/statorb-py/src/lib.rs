//! PyO3 0.28 + numpy 0.28 native Python extension module `_statorb`.

mod advanced;
mod inversion;
mod io_bind;
mod prop_ephem;

use std::path::PathBuf;
use std::sync::Arc;

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use rayon::prelude::*;
use statorb_core::analysis::{
    apparent_magnitude_hg as core_apparent_magnitude_hg,
    apparent_magnitude_hg1g2 as core_apparent_magnitude_hg1g2,
    classify_orbit as core_classify_orbit, fit_hg_phase_curve as core_fit_hg_phase_curve,
    moid as core_moid, tisserand_parameter as core_tisserand_parameter, OrbitClass,
};
use statorb_core::constants::GM_SUN;
use statorb_core::elements::{
    cartesian_to_cometary, cartesian_to_delaunay, cartesian_to_equinoctial, cartesian_to_keplerian,
    cartesian_to_poincare, cometary_to_cartesian, delaunay_to_cartesian, equinoctial_to_cartesian,
    jacobian_cartesian_wrt_cometary, jacobian_cartesian_wrt_keplerian,
    jacobian_cometary_wrt_cartesian, jacobian_keplerian_wrt_cartesian, keplerian_to_cartesian,
    poincare_to_cartesian,
};
use statorb_core::{
    CartesianElements, CometaryElements, DelaunayElements, ElementType, Epoch, EquinoctialElements,
    Frame, KeplerianElements, Mat6, PoincareElements, StatOrbError, TimeScale, Vec3, Vec6,
};
use statorb_dynamics::{
    de440_asteroids_from_spk, BulirschStoer, ForceConfig, GaussRadau15, MassivePerturber,
    NBodyForceModel, Propagator, SpkAsteroidPerturber, UniversalTwoBody,
};
use statorb_ephem::{
    observatory_geocentric_state_eop, observer_heliocentric_state_eop, AnalyticalEphemeris, Body,
    EopTable, ObservatoryCatalog, ObserverState, PlanetaryEphemeris, SpkEphemeris,
};
use statorb_io::ObservationSet;

/// Convert an `StatOrbError` into an appropriate Python exception.
pub(crate) fn to_py_err(err: StatOrbError) -> PyErr {
    match err {
        StatOrbError::InvalidArgument(msg)
        | StatOrbError::Parse(msg)
        | StatOrbError::UnknownObservatory(msg)
        | StatOrbError::InsufficientData(msg) => PyValueError::new_err(msg),
        StatOrbError::Io(e) => PyIOError::new_err(e.to_string()),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

/// Parse timescale string (case-insensitive) or numeric code string (`"1"`..`"5"`).
pub(crate) fn parse_timescale(s: &str) -> PyResult<TimeScale> {
    match s.trim().to_ascii_uppercase().as_str() {
        "UTC" | "1" => Ok(TimeScale::Utc),
        "UT1" | "2" => Ok(TimeScale::Ut1),
        "TT" | "TDT" | "ET" | "3" => Ok(TimeScale::Tt),
        "TAI" | "4" => Ok(TimeScale::Tai),
        "TDB" | "5" => Ok(TimeScale::Tdb),
        _ => Err(PyValueError::new_err(format!(
            "unknown timescale '{s}' (expected UTC, UT1, TT, TAI, or TDB)"
        ))),
    }
}

/// Parse reference frame string (case-insensitive).
pub(crate) fn parse_frame(s: &str) -> PyResult<Frame> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ecliptic" | "ecl" | "eclipj2000" => Ok(Frame::Ecliptic),
        "equatorial" | "eq" | "icrf" | "j2000" => Ok(Frame::Equatorial),
        _ => Err(PyValueError::new_err(format!(
            "unknown frame '{s}' (expected 'ecliptic' or 'equatorial')"
        ))),
    }
}

/// Parse orbital element type from either string name or integer code (1..=6).
pub(crate) fn parse_element_type(obj: &Bound<'_, PyAny>) -> PyResult<ElementType> {
    if let Ok(code) = obj.extract::<i32>() {
        return ElementType::from_code(code).map_err(to_py_err);
    }
    let s: String = obj.extract().map_err(|_| {
        PyValueError::new_err("element type must be a string name or integer code (1..6)")
    })?;
    match s.trim().to_ascii_lowercase().as_str() {
        "cart" | "cartesian" | "1" => Ok(ElementType::Cartesian),
        "com" | "cometary" | "2" => Ok(ElementType::Cometary),
        "kep" | "keplerian" | "3" => Ok(ElementType::Keplerian),
        "del" | "delaunay" | "4" => Ok(ElementType::Delaunay),
        "poi" | "poincare" | "poincaré" | "5" => Ok(ElementType::Poincare),
        "equ" | "eqx" | "equinoctial" | "6" => Ok(ElementType::Equinoctial),
        _ => Err(PyValueError::new_err(format!(
            "unknown element type '{s}' (expected cartesian, cometary, keplerian, delaunay, poincare, or equinoctial)"
        ))),
    }
}

/// Parse Solar System body name (case-insensitive).
pub(crate) fn parse_body(name: &str) -> PyResult<Body> {
    match name.trim().to_ascii_lowercase().as_str() {
        "sun" | "10" => Ok(Body::Sun),
        "mercury" | "1" | "199" => Ok(Body::Mercury),
        "venus" | "2" | "299" => Ok(Body::Venus),
        "emb" | "earth_moon_barycenter" | "earth-moon barycenter" | "earth-moon" | "3" => {
            Ok(Body::EarthMoonBarycenter)
        }
        "earth" | "399" => Ok(Body::Earth),
        "moon" | "301" => Ok(Body::Moon),
        "mars" | "4" | "499" => Ok(Body::Mars),
        "jupiter" | "5" | "599" => Ok(Body::Jupiter),
        "saturn" | "6" | "699" => Ok(Body::Saturn),
        "uranus" | "7" | "799" => Ok(Body::Uranus),
        "neptune" | "8" | "899" => Ok(Body::Neptune),
        "pluto" | "9" | "999" => Ok(Body::Pluto),
        _ => Err(PyValueError::new_err(format!(
            "unknown solar system body '{name}'"
        ))),
    }
}

/// Parse dynamical model selector (`"2"` / `"2-body"` vs `"N"` / `"n-body"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DynModelKind {
    TwoBody,
    NBody,
}

pub(crate) fn parse_dyn_model(s: &str) -> PyResult<DynModelKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "2" | "2-body" | "2body" | "twobody" | "two-body" | "kepler" => Ok(DynModelKind::TwoBody),
        "n" | "n-body" | "nbody" => Ok(DynModelKind::NBody),
        _ => Err(PyValueError::new_err(format!(
            "unknown dyn_model '{s}' (expected '2'/'2-body' or 'N'/'n-body')"
        ))),
    }
}

/// Parse numerical integrator selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntegratorKind {
    Ias15,
    BulirschStoer,
}

pub(crate) fn parse_integrator(s: &str) -> PyResult<IntegratorKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "ias15" | "radau" | "gauss-radau" | "gauss_radau" | "ra15" => Ok(IntegratorKind::Ias15),
        "bs" | "bulirsch-stoer" | "bulirsch_stoer" | "bulirschstoer" => {
            Ok(IntegratorKind::BulirschStoer)
        }
        _ => Err(PyValueError::new_err(format!(
            "unknown integrator '{s}' (expected 'ias15' or 'bulirsch-stoer')"
        ))),
    }
}

/// Run a closure with a concrete `Propagator` selected by `(dyn_model, integrator, relativity, frame)`,
/// automatically attaching any DE440/DE441 massive asteroid perturbers present in `asteroid_spk`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn with_propagator<R, F>(
    dyn_model: DynModelKind,
    integrator: IntegratorKind,
    relativity: bool,
    frame: Frame,
    ephem: &dyn PlanetaryEphemeris,
    asteroid_spk: Option<&SpkEphemeris>,
    f: F,
) -> R
where
    F: FnOnce(&dyn Propagator) -> R,
{
    match dyn_model {
        DynModelKind::TwoBody => {
            let prop = UniversalTwoBody::new(GM_SUN);
            f(&prop)
        }
        DynModelKind::NBody => {
            let config = ForceConfig {
                relativity,
                ..ForceConfig::default()
            };
            let ast_perturbers: Vec<SpkAsteroidPerturber<'_>> = match asteroid_spk {
                Some(spk) => de440_asteroids_from_spk(spk),
                None => Vec::new(),
            };
            let ast_refs: Vec<&dyn MassivePerturber> = ast_perturbers
                .iter()
                .map(|p| p as &dyn MassivePerturber)
                .collect();
            let force = NBodyForceModel::new(ephem, config, frame).with_asteroids(ast_refs);
            match integrator {
                IntegratorKind::Ias15 => {
                    let prop = GaussRadau15::new(&force);
                    f(&prop)
                }
                IntegratorKind::BulirschStoer => {
                    let prop = BulirschStoer::new(&force);
                    f(&prop)
                }
            }
        }
    }
}

/// Extract a length-`n` `Vec<f64>` from either a scalar float or a 1D NumPy array / sequence.
pub(crate) fn extract_f64_vec_or_scalar(
    obj: &Bound<'_, PyAny>,
    n: usize,
    name: &str,
) -> PyResult<Vec<f64>> {
    if let Ok(val) = obj.extract::<f64>() {
        return Ok(vec![val; n]);
    }
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let view = arr.as_array();
        if view.len() == n {
            return Ok(view.iter().copied().collect());
        } else if view.len() == 1 {
            return Ok(vec![view[0]; n]);
        } else {
            return Err(PyValueError::new_err(format!(
                "{name} must have length {n} (or 1), got {}",
                view.len()
            )));
        }
    }
    let vec: Vec<f64> = obj.extract().map_err(|_| {
        PyValueError::new_err(format!("{name} must be a float or 1D sequence of floats"))
    })?;
    if vec.len() == n {
        Ok(vec)
    } else if vec.len() == 1 {
        Ok(vec![vec[0]; n])
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must have length {n} (or 1), got {}",
            vec.len()
        )))
    }
}

/// Extract a 6-element vector from a 1D NumPy array or Python sequence.
pub(crate) fn extract_vec6(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<[f64; 6]> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let view = arr.as_array();
        if view.len() != 6 {
            return Err(PyValueError::new_err(format!(
                "{name} must have length 6, got {}",
                view.len()
            )));
        }
        return Ok(std::array::from_fn(|i| view[i]));
    }
    let v: Vec<f64> = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a length-6 array/sequence")))?;
    if v.len() != 6 {
        return Err(PyValueError::new_err(format!(
            "{name} must have length 6, got {}",
            v.len()
        )));
    }
    Ok(std::array::from_fn(|i| v[i]))
}

/// Extract a 3-element vector from a 1D NumPy array or Python sequence.
pub(crate) fn extract_vec3(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec3> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
        let view = arr.as_array();
        if view.len() != 3 {
            return Err(PyValueError::new_err(format!(
                "{name} must have length 3, got {}",
                view.len()
            )));
        }
        return Ok(Vec3::new(view[0], view[1], view[2]));
    }
    let v: Vec<f64> = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a length-3 array/sequence")))?;
    if v.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} must have length 3, got {}",
            v.len()
        )));
    }
    Ok(Vec3::new(v[0], v[1], v[2]))
}

/// Extract a 6x6 matrix from a 2D NumPy array (C or F order) or nested sequence.
pub(crate) fn extract_mat6(obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Mat6> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'_, f64>>() {
        let view = arr.as_array();
        if view.shape() != [6, 6] {
            return Err(PyValueError::new_err(format!(
                "{name} must have shape (6, 6), got {:?}",
                view.shape()
            )));
        }
        let mut m = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                m[i][j] = view[[i, j]];
            }
        }
        return Ok(Mat6(m));
    }
    let rows: Vec<Vec<f64>> = obj
        .extract()
        .map_err(|_| PyValueError::new_err(format!("{name} must be a (6, 6) array")))?;
    if rows.len() != 6 || rows.iter().any(|r| r.len() != 6) {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (6, 6)"
        )));
    }
    let mut m = [[0.0; 6]; 6];
    for i in 0..6 {
        for j in 0..6 {
            m[i][j] = rows[i][j];
        }
    }
    Ok(Mat6(m))
}

/// Extract an (N, 6) array from a 2D NumPy array (any memory layout).
pub(crate) fn extract_nx6(arr: PyReadonlyArray2<'_, f64>, name: &str) -> PyResult<Vec<[f64; 6]>> {
    let view = arr.as_array();
    if view.ndim() != 2 || view.ncols() != 6 {
        return Err(PyValueError::new_err(format!(
            "{name} must have shape (N, 6), got {:?}",
            view.shape()
        )));
    }
    let n = view.nrows();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push([
            view[[i, 0]],
            view[[i, 1]],
            view[[i, 2]],
            view[[i, 3]],
            view[[i, 4]],
            view[[i, 5]],
        ]);
    }
    Ok(out)
}

/// Convert a `Mat6` into a 2D NumPy `(6, 6)` array.
pub(crate) fn mat6_to_pyarray<'py>(py: Python<'py>, m: Mat6) -> Bound<'py, PyArray2<f64>> {
    let mut flat = Vec::with_capacity(36);
    for row in &m.0 {
        flat.extend_from_slice(row);
    }
    Array2::from_shape_vec((6, 6), flat)
        .expect("6x6 shape matches 36 elements")
        .into_pyarray(py)
}

/// Build an `ObserverState` for each observation in an `ObservationSet` in `Frame::Equatorial`,
/// optionally applying an IERS [`EopTable`].
pub(crate) fn build_observers_for_obs_set_eop(
    obs_set: &ObservationSet,
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
) -> statorb_core::Result<Vec<ObserverState>> {
    let mut out = Vec::with_capacity(obs_set.observations.len());
    for obs in &obs_set.observations {
        if let Some(offset) = obs.observer_offset_au {
            let sun_bary_vel = ephem
                .sun_state_barycentric(obs.epoch, Frame::Equatorial)?
                .vel();
            if obs.observer_offset_is_heliocentric {
                out.push(ObserverState {
                    epoch: obs.epoch,
                    pos_helio: offset,
                    vel_helio: Vec3::ZERO,
                    frame: Frame::Equatorial,
                    sun_bary_vel,
                });
            } else {
                let earth =
                    ephem.body_state_heliocentric(Body::Earth, obs.epoch, Frame::Equatorial)?;
                out.push(ObserverState {
                    epoch: obs.epoch,
                    pos_helio: earth.pos() + offset,
                    vel_helio: earth.vel(),
                    frame: Frame::Equatorial,
                    sun_bary_vel,
                });
            }
        } else {
            let site = catalog.get(&obs.obs_code)?;
            let st =
                observer_heliocentric_state_eop(site, obs.epoch, ephem, Frame::Equatorial, eop)?;
            out.push(st);
        }
    }
    Ok(out)
}

/// Build an `ObserverState` for each observation in an `ObservationSet` in `Frame::Equatorial`.
pub(crate) fn build_observers_for_obs_set(
    obs_set: &ObservationSet,
    ephem: &dyn PlanetaryEphemeris,
    catalog: &ObservatoryCatalog,
) -> statorb_core::Result<Vec<ObserverState>> {
    build_observers_for_obs_set_eop(obs_set, ephem, catalog, None)
}

/// Resolve an optional Python `EphemerisContext` into its optional IERS [`EopTable`].
pub(crate) fn resolve_eop(ctx: Option<&EphemerisContext>) -> Option<Arc<EopTable>> {
    ctx.and_then(|c| c.eop.as_ref().map(Arc::clone))
}

/// Resolve an optional Python `EphemerisContext` into thread-safe `Arc` handles
/// `(ephem, catalog, active_asteroid_spk)`.
pub(crate) fn resolve_context(
    ctx: Option<&EphemerisContext>,
) -> (
    Arc<dyn PlanetaryEphemeris>,
    Arc<ObservatoryCatalog>,
    Option<Arc<SpkEphemeris>>,
) {
    match ctx {
        Some(c) => (
            Arc::clone(&c.ephem),
            Arc::clone(&c.catalog),
            if c.include_asteroids && c.asteroid_count > 0 {
                c.spk.as_ref().map(Arc::clone)
            } else {
                None
            },
        ),
        None => (
            Arc::new(AnalyticalEphemeris::new()),
            Arc::new(ObservatoryCatalog::builtin()),
            None,
        ),
    }
}

/// Thread-safe planetary ephemeris and MPC observatory catalog context.
#[pyclass(frozen)]
pub struct EphemerisContext {
    pub(crate) ephem: Arc<dyn PlanetaryEphemeris>,
    pub(crate) spk: Option<Arc<SpkEphemeris>>,
    pub(crate) include_asteroids: bool,
    pub(crate) asteroid_count: usize,
    pub(crate) catalog: Arc<ObservatoryCatalog>,
    pub(crate) eop: Option<Arc<EopTable>>,
    pub(crate) spk_loaded: bool,
}

fn load_catalog(obscode_path: Option<&std::path::Path>) -> PyResult<ObservatoryCatalog> {
    let mut cat = ObservatoryCatalog::builtin();
    if let Some(path) = obscode_path {
        if !path.as_os_str().is_empty() {
            let file_cat = ObservatoryCatalog::from_mpc_file(path).map_err(to_py_err)?;
            cat.merge(file_cat);
        }
    }
    Ok(cat)
}

fn load_eop(eop_path: Option<&std::path::Path>) -> PyResult<Option<Arc<EopTable>>> {
    if let Some(path) = eop_path {
        if !path.as_os_str().is_empty() {
            let table = EopTable::from_finals2000a_file(path).map_err(to_py_err)?;
            return Ok(Some(Arc::new(table)));
        }
    }
    Ok(None)
}

/// Extract either a single SPK path (`str` / `Path`) or a sequence (`list` / `tuple`) of SPK paths.
fn extract_spk_paths(spk_path: &Bound<'_, PyAny>) -> PyResult<Vec<PathBuf>> {
    if let Ok(single) = spk_path.extract::<PathBuf>() {
        return Ok(vec![single]);
    }
    if let Ok(many) = spk_path.extract::<Vec<PathBuf>>() {
        if many.is_empty() {
            return Err(PyValueError::new_err(
                "spk_path sequence must contain at least one SPK file path",
            ));
        }
        return Ok(many);
    }
    Err(PyValueError::new_err(
        "spk_path must be a file path (str/Path) or a sequence of file paths",
    ))
}

#[pymethods]
impl EphemerisContext {
    /// Construct a context backed by the built-in analytical planetary ephemeris.
    #[staticmethod]
    #[pyo3(signature = (obscode_path=None, eop_path=None))]
    fn analytical(obscode_path: Option<PathBuf>, eop_path: Option<PathBuf>) -> PyResult<Self> {
        let cat = load_catalog(obscode_path.as_deref())?;
        let eop = load_eop(eop_path.as_deref())?;
        Ok(Self {
            ephem: Arc::new(AnalyticalEphemeris::new()),
            spk: None,
            include_asteroids: false,
            asteroid_count: 0,
            catalog: Arc::new(cat),
            eop,
            spk_loaded: false,
        })
    }

    /// Construct a context backed by one or more NAIF/JPL binary SPK (`.bsp`) files
    /// (e.g. `de440s.bsp` or `[de440s.bsp, sb441-n16.bsp]`).
    #[staticmethod]
    #[pyo3(signature = (spk_path, obscode_path=None, include_asteroids=true, eop_path=None))]
    fn from_spk(
        spk_path: &Bound<'_, PyAny>,
        obscode_path: Option<PathBuf>,
        include_asteroids: bool,
        eop_path: Option<PathBuf>,
    ) -> PyResult<Self> {
        let paths = extract_spk_paths(spk_path)?;
        let spk = Arc::new(SpkEphemeris::from_files(&paths).map_err(to_py_err)?);
        let asteroid_count = if include_asteroids {
            de440_asteroids_from_spk(spk.as_ref()).len()
        } else {
            0
        };
        let ephem: Arc<dyn PlanetaryEphemeris> = Arc::clone(&spk) as Arc<dyn PlanetaryEphemeris>;
        let cat = load_catalog(obscode_path.as_deref())?;
        let eop = load_eop(eop_path.as_deref())?;
        Ok(Self {
            ephem,
            spk: Some(spk),
            include_asteroids,
            asteroid_count,
            catalog: Arc::new(cat),
            eop,
            spk_loaded: true,
        })
    }

    /// Return heliocentric state `[x, y, z, vx, vy, vz]` (AU, AU/day) of a Solar System body.
    #[pyo3(signature = (body_name, mjd, timescale="TT", frame="ecliptic"))]
    fn body_state<'py>(
        &self,
        py: Python<'py>,
        body_name: &str,
        mjd: f64,
        timescale: &str,
        frame: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let body = parse_body(body_name)?;
        let ts = parse_timescale(timescale)?;
        let fr = parse_frame(frame)?;
        let epoch = Epoch::from_mjd(mjd, ts);
        let st = self
            .ephem
            .body_state_heliocentric(body, epoch, fr)
            .map_err(to_py_err)?;
        Ok(st.0.to_vec().into_pyarray(py))
    }

    /// Return heliocentric observer state `[x, y, z, vx, vy, vz]` (AU, AU/day) for an MPC code.
    #[pyo3(signature = (obs_code, mjd, timescale="TT", frame="equatorial"))]
    fn observer_state<'py>(
        &self,
        py: Python<'py>,
        obs_code: &str,
        mjd: f64,
        timescale: &str,
        frame: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let ts = parse_timescale(timescale)?;
        let fr = parse_frame(frame)?;
        let epoch = Epoch::from_mjd(mjd, ts);
        let site = self.catalog.get(obs_code.trim()).map_err(to_py_err)?;
        let obs = observer_heliocentric_state_eop(
            site,
            epoch,
            self.ephem.as_ref(),
            fr,
            self.eop.as_deref(),
        )
        .map_err(to_py_err)?;
        let v = Vec6::from_pos_vel(obs.pos_helio, obs.vel_helio);
        Ok(v.0.to_vec().into_pyarray(py))
    }

    /// Return geocentric observer state `[x, y, z, vx, vy, vz]` (AU, AU/day) for an MPC code.
    #[pyo3(signature = (obs_code, mjd, timescale="TT", frame="equatorial"))]
    fn geocentric_observer_state<'py>(
        &self,
        py: Python<'py>,
        obs_code: &str,
        mjd: f64,
        timescale: &str,
        frame: &str,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let ts = parse_timescale(timescale)?;
        let fr = parse_frame(frame)?;
        let epoch = Epoch::from_mjd(mjd, ts);
        let site = self.catalog.get(obs_code.trim()).map_err(to_py_err)?;
        let v = observatory_geocentric_state_eop(site, epoch, fr, self.eop.as_deref())
            .map_err(to_py_err)?;
        Ok(v.0.to_vec().into_pyarray(py))
    }

    /// True if an IERS Earth Orientation Parameter (`finals2000A`) table is loaded in this context.
    #[getter]
    fn has_eop(&self) -> bool {
        self.eop.is_some()
    }

    /// True if this context was loaded from a JPL SPK/BSP file.
    #[getter]
    fn is_spk(&self) -> bool {
        self.spk_loaded
    }

    /// Number of active DE440/DE441 massive main-belt asteroid perturbers loaded in this context.
    #[getter]
    fn asteroid_perturber_count(&self) -> usize {
        self.asteroid_count
    }

    /// Number of MPC observatories loaded in this context.
    #[getter]
    fn observatory_count(&self) -> usize {
        self.catalog.len()
    }

    /// Check whether an MPC observatory code is present in this context.
    fn has_observatory(&self, obs_code: &str) -> bool {
        self.catalog.contains(obs_code.trim())
    }
}

// ---------------------------------------------------------------------------
// Time & Orbital Element Transformations
// ---------------------------------------------------------------------------

/// Convert MJD from `from_scale` to `to_scale`.
#[pyfunction]
fn convert_epoch(mjd: f64, from_scale: &str, to_scale: &str) -> PyResult<f64> {
    let src = parse_timescale(from_scale)?;
    let dst = parse_timescale(to_scale)?;
    Ok(Epoch::from_mjd(mjd, src).mjd(dst))
}

/// Parse an ISO-8601 UTC timestamp string and return MJD in `scale`.
#[pyfunction]
#[pyo3(signature = (iso_str, scale="TT"))]
fn iso_to_mjd(iso_str: &str, scale: &str) -> PyResult<f64> {
    let ts = parse_timescale(scale)?;
    let epoch = Epoch::from_iso8601(iso_str).map_err(to_py_err)?;
    Ok(epoch.mjd(ts))
}

/// Format an MJD (given in `scale`) as an ADES-compliant ISO-8601 UTC timestamp string.
#[pyfunction]
#[pyo3(signature = (mjd, scale="TT"))]
fn mjd_to_iso(mjd: f64, scale: &str) -> PyResult<String> {
    let ts = parse_timescale(scale)?;
    Ok(Epoch::from_mjd(mjd, ts).to_iso8601())
}

pub(crate) fn elem_vec_to_cartesian(
    v: [f64; 6],
    elem_type: ElementType,
    epoch: Epoch,
    frame: Frame,
) -> statorb_core::Result<CartesianElements> {
    let v6 = Vec6(v);
    match elem_type {
        ElementType::Cartesian => Ok(CartesianElements::from_vec6(v6, frame)),
        ElementType::Keplerian => {
            Ok(keplerian_to_cartesian(&KeplerianElements::from_vec6(v6), GM_SUN)?.in_frame(frame))
        }
        ElementType::Cometary => {
            Ok(
                cometary_to_cartesian(&CometaryElements::from_vec6(v6), epoch, GM_SUN)?
                    .in_frame(frame),
            )
        }
        ElementType::Equinoctial => Ok(equinoctial_to_cartesian(
            &EquinoctialElements::from_vec6(v6),
            GM_SUN,
        )?
        .in_frame(frame)),
        ElementType::Delaunay => {
            Ok(delaunay_to_cartesian(&DelaunayElements::from_vec6(v6), GM_SUN)?.in_frame(frame))
        }
        ElementType::Poincare => {
            Ok(poincare_to_cartesian(&PoincareElements::from_vec6(v6), GM_SUN)?.in_frame(frame))
        }
    }
}

pub(crate) fn cartesian_to_elem_vec(
    c: &CartesianElements,
    elem_type: ElementType,
    epoch: Epoch,
    frame: Frame,
) -> statorb_core::Result<[f64; 6]> {
    match elem_type {
        ElementType::Cartesian => Ok(c.in_frame(frame).to_vec6().0),
        ElementType::Keplerian => {
            let c_ecl = c.in_frame(Frame::Ecliptic);
            Ok(cartesian_to_keplerian(&c_ecl, GM_SUN)?.to_vec6().0)
        }
        ElementType::Cometary => {
            let c_ecl = c.in_frame(Frame::Ecliptic);
            Ok(cartesian_to_cometary(&c_ecl, epoch, GM_SUN)?.to_vec6().0)
        }
        ElementType::Equinoctial => {
            let c_ecl = c.in_frame(Frame::Ecliptic);
            Ok(cartesian_to_equinoctial(&c_ecl, GM_SUN)?.to_vec6().0)
        }
        ElementType::Delaunay => {
            let c_ecl = c.in_frame(Frame::Ecliptic);
            Ok(cartesian_to_delaunay(&c_ecl, GM_SUN)?.to_vec6().0)
        }
        ElementType::Poincare => {
            let c_ecl = c.in_frame(Frame::Ecliptic);
            Ok(cartesian_to_poincare(&c_ecl, GM_SUN)?.to_vec6().0)
        }
    }
}

fn transform_one_elem(
    v: [f64; 6],
    from_type: ElementType,
    to_type: ElementType,
    epoch: Epoch,
    frame: Frame,
) -> statorb_core::Result<[f64; 6]> {
    if from_type == to_type {
        return Ok(v);
    }
    let cart = elem_vec_to_cartesian(v, from_type, epoch, frame)?;
    cartesian_to_elem_vec(&cart, to_type, epoch, frame)
}

/// Batch transform `(N, 6)` orbital elements between any pair of element sets (GIL released).
#[pyfunction]
#[pyo3(signature = (elements_nx6, from_type, to_type, epochs_mjd_tt, frame="ecliptic"))]
fn transform_elements<'py>(
    py: Python<'py>,
    elements_nx6: PyReadonlyArray2<'_, f64>,
    from_type: &Bound<'_, PyAny>,
    to_type: &Bound<'_, PyAny>,
    epochs_mjd_tt: &Bound<'_, PyAny>,
    frame: &str,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = extract_nx6(elements_nx6, "elements_nx6")?;
    let n = rows.len();
    let src_ty = parse_element_type(from_type)?;
    let dst_ty = parse_element_type(to_type)?;
    let fr = parse_frame(frame)?;
    let epochs = extract_f64_vec_or_scalar(epochs_mjd_tt, n, "epochs_mjd_tt")?;

    let results: statorb_core::Result<Vec<[f64; 6]>> = py.detach(|| {
        rows.par_iter()
            .zip(epochs.par_iter())
            .map(|(&v, &mjd)| {
                let ep = Epoch::from_mjd(mjd, TimeScale::Tt);
                transform_one_elem(v, src_ty, dst_ty, ep, fr)
            })
            .collect()
    });
    let out = results.map_err(to_py_err)?;
    let mut flat = Vec::with_capacity(n * 6);
    for r in out {
        flat.extend_from_slice(&r);
    }
    let arr =
        Array2::from_shape_vec((n, 6), flat).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

fn fd_jacobian_elem(
    v: [f64; 6],
    from_type: ElementType,
    to_type: ElementType,
    epoch: Epoch,
) -> statorb_core::Result<Mat6> {
    let mut jac = [[0.0; 6]; 6];
    for j in 0..6 {
        let h = 1e-7 * v[j].abs().max(1.0);
        let mut vp = v;
        let mut vm = v;
        vp[j] += h;
        vm[j] -= h;
        let fp = transform_one_elem(vp, from_type, to_type, epoch, Frame::Ecliptic)?;
        let fm = transform_one_elem(vm, from_type, to_type, epoch, Frame::Ecliptic)?;
        for i in 0..6 {
            jac[i][j] = (fp[i] - fm[i]) / (2.0 * h);
        }
    }
    Ok(Mat6(jac))
}

/// Compute 6x6 transformation Jacobian `d(to_elements) / d(from_elements)` in J2000 Ecliptic.
#[pyfunction]
fn jacobian_elements<'py>(
    py: Python<'py>,
    elements_6: &Bound<'_, PyAny>,
    from_type: &Bound<'_, PyAny>,
    to_type: &Bound<'_, PyAny>,
    epoch_mjd_tt: f64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let v = extract_vec6(elements_6, "elements_6")?;
    let src_ty = parse_element_type(from_type)?;
    let dst_ty = parse_element_type(to_type)?;
    let epoch = Epoch::from_mjd(epoch_mjd_tt, TimeScale::Tt);

    if src_ty == dst_ty {
        return Ok(mat6_to_pyarray(py, Mat6::IDENTITY));
    }

    let v6 = Vec6(v);
    let jac = match (src_ty, dst_ty) {
        (ElementType::Keplerian, ElementType::Cartesian) => {
            jacobian_cartesian_wrt_keplerian(&KeplerianElements::from_vec6(v6), GM_SUN)
        }
        (ElementType::Cartesian, ElementType::Keplerian) => {
            let c = CartesianElements::from_vec6(v6, Frame::Ecliptic);
            jacobian_keplerian_wrt_cartesian(&c, GM_SUN)
        }
        (ElementType::Cometary, ElementType::Cartesian) => {
            jacobian_cartesian_wrt_cometary(&CometaryElements::from_vec6(v6), epoch, GM_SUN)
        }
        (ElementType::Cartesian, ElementType::Cometary) => {
            let c = CartesianElements::from_vec6(v6, Frame::Ecliptic);
            jacobian_cometary_wrt_cartesian(&c, epoch, GM_SUN)
        }
        (ElementType::Keplerian, ElementType::Cometary) => {
            let kep = KeplerianElements::from_vec6(v6);
            let cart = keplerian_to_cartesian(&kep, GM_SUN).map_err(to_py_err)?;
            let j_ck = jacobian_cartesian_wrt_keplerian(&kep, GM_SUN).map_err(to_py_err)?;
            let j_com_c =
                jacobian_cometary_wrt_cartesian(&cart, epoch, GM_SUN).map_err(to_py_err)?;
            Ok(j_com_c.mul_mat(j_ck))
        }
        (ElementType::Cometary, ElementType::Keplerian) => {
            let com = CometaryElements::from_vec6(v6);
            let cart = cometary_to_cartesian(&com, epoch, GM_SUN).map_err(to_py_err)?;
            let j_cc = jacobian_cartesian_wrt_cometary(&com, epoch, GM_SUN).map_err(to_py_err)?;
            let j_kc = jacobian_keplerian_wrt_cartesian(&cart, GM_SUN).map_err(to_py_err)?;
            Ok(j_kc.mul_mat(j_cc))
        }
        _ => fd_jacobian_elem(v, src_ty, dst_ty, epoch),
    }
    .map_err(to_py_err)?;

    Ok(mat6_to_pyarray(py, jac))
}

// ---------------------------------------------------------------------------
// Analysis & Photometry
// ---------------------------------------------------------------------------

/// Compute Minimum Orbit Intersection Distance (MOID) in AU between two Keplerian orbits.
#[pyfunction]
fn moid(kep1_6: &Bound<'_, PyAny>, kep2_6: &Bound<'_, PyAny>) -> PyResult<f64> {
    let k1 = KeplerianElements::from_vec6(Vec6(extract_vec6(kep1_6, "kep1_6")?));
    let k2 = KeplerianElements::from_vec6(Vec6(extract_vec6(kep2_6, "kep2_6")?));
    core_moid(&k1, &k2).map_err(to_py_err)
}

/// Compute Tisserand parameter with respect to a perturbing planet (default Jupiter a=5.203363 AU).
#[pyfunction]
#[pyo3(signature = (kep_6, a_planet=5.203363))]
fn tisserand_parameter(kep_6: &Bound<'_, PyAny>, a_planet: f64) -> PyResult<f64> {
    let k = KeplerianElements::from_vec6(Vec6(extract_vec6(kep_6, "kep_6")?));
    Ok(core_tisserand_parameter(&k, a_planet))
}

/// Classify a Keplerian orbit using standard JPL SBDB / MPC dynamical boundaries.
#[pyfunction]
fn classify_orbit(kep_6: &Bound<'_, PyAny>) -> PyResult<String> {
    let k = KeplerianElements::from_vec6(Vec6(extract_vec6(kep_6, "kep_6")?));
    let label = match core_classify_orbit(&k) {
        OrbitClass::Atira => "Atira",
        OrbitClass::Aten => "Aten",
        OrbitClass::Apollo => "Apollo",
        OrbitClass::Amor => "Amor",
        OrbitClass::MarsCrosser => "MarsCrosser",
        OrbitClass::InnerMainBelt => "InnerMainBelt",
        OrbitClass::MainBelt => "MainBelt",
        OrbitClass::OuterMainBelt => "OuterMainBelt",
        OrbitClass::JupiterTrojan => "JupiterTrojan",
        OrbitClass::Centaur => "Centaur",
        OrbitClass::TransNeptunian => "TransNeptunian",
        OrbitClass::Hyperbolic => "Hyperbolic",
        OrbitClass::Comet => "Comet",
        OrbitClass::Other => "Other",
    };
    Ok(label.to_string())
}

/// Bowell et al. (1989) IAU H-G apparent V-band magnitude.
#[pyfunction]
fn apparent_magnitude_hg(h: f64, g: f64, r_helio: f64, delta: f64, phase_rad: f64) -> f64 {
    core_apparent_magnitude_hg(h, g, r_helio, delta, phase_rad)
}

/// Muinonen et al. (2010) IAU H-G1-G2 apparent V-band magnitude.
#[pyfunction]
fn apparent_magnitude_hg1g2(
    h: f64,
    g1: f64,
    g2: f64,
    r_helio: f64,
    delta: f64,
    phase_rad: f64,
) -> f64 {
    core_apparent_magnitude_hg1g2(h, g1, g2, r_helio, delta, phase_rad)
}

/// Fit Bowell et al. (1989) `(H, G)` phase curve to observed magnitudes, returning `(H, G, rms)`.
#[pyfunction]
#[pyo3(signature = (r_helio, delta, phase_rad, v_mag, fixed_g=None))]
fn fit_hg_phase_curve(
    r_helio: &Bound<'_, PyAny>,
    delta: &Bound<'_, PyAny>,
    phase_rad: &Bound<'_, PyAny>,
    v_mag: &Bound<'_, PyAny>,
    fixed_g: Option<f64>,
) -> PyResult<(f64, f64, f64)> {
    let extract_1d = |obj: &Bound<'_, PyAny>, name: &str| -> PyResult<Vec<f64>> {
        if let Ok(arr) = obj.extract::<PyReadonlyArray1<'_, f64>>() {
            return Ok(arr.as_array().iter().copied().collect());
        }
        obj.extract::<Vec<f64>>()
            .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D array or sequence")))
    };
    let r = extract_1d(r_helio, "r_helio")?;
    let d = extract_1d(delta, "delta")?;
    let p = extract_1d(phase_rad, "phase_rad")?;
    let v = extract_1d(v_mag, "v_mag")?;
    core_fit_hg_phase_curve(&r, &d, &p, &v, fixed_g).map_err(to_py_err)
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

#[pymodule]
fn _statorb(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    // Ephemeris & Observatory context
    m.add_class::<EphemerisContext>()?;

    // Time & Elements
    m.add_function(wrap_pyfunction!(convert_epoch, m)?)?;
    m.add_function(wrap_pyfunction!(iso_to_mjd, m)?)?;
    m.add_function(wrap_pyfunction!(mjd_to_iso, m)?)?;
    m.add_function(wrap_pyfunction!(transform_elements, m)?)?;
    m.add_function(wrap_pyfunction!(jacobian_elements, m)?)?;

    // Propagation & Ephemerides
    m.add_function(wrap_pyfunction!(prop_ephem::propagate_batch, m)?)?;
    m.add_function(wrap_pyfunction!(prop_ephem::ephemeris_batch, m)?)?;
    m.add_function(wrap_pyfunction!(prop_ephem::ephemeris_full_batch, m)?)?;
    m.add_function(wrap_pyfunction!(prop_ephem::ephemeris_covariance_batch, m)?)?;

    // I/O & Weighting
    m.add_function(wrap_pyfunction!(io_bind::parse_mpc80, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_mpc80_file, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::write_mpc80, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_ades_psv, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::write_ades_psv, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_ades_xml, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::write_ades_xml, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_gaia_csv, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_mpcorb, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_des_orbits, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::parse_oorb_conf, m)?)?;
    m.add_function(wrap_pyfunction!(io_bind::apply_veres2017_weights, m)?)?;

    // Orbit Inversion & Linking
    m.add_function(wrap_pyfunction!(inversion::solve_lambert, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::differential_correction, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::statistical_ranging, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::volume_of_variation, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::covariance_sampling, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::virtual_observation_mcmc, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::observation_sampling, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::mass_estimation_mcmc, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::simplex_optimize, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::ephemeris_linking, m)?)?;
    m.add_function(wrap_pyfunction!(inversion::orbit_linking, m)?)?;

    // Analysis & Photometry
    m.add_function(wrap_pyfunction!(moid, m)?)?;
    m.add_function(wrap_pyfunction!(tisserand_parameter, m)?)?;
    m.add_function(wrap_pyfunction!(classify_orbit, m)?)?;
    m.add_function(wrap_pyfunction!(apparent_magnitude_hg, m)?)?;
    m.add_function(wrap_pyfunction!(apparent_magnitude_hg1g2, m)?)?;
    m.add_function(wrap_pyfunction!(fit_hg_phase_curve, m)?)?;

    // v0.2 Advanced Astrodynamics, Planetary Defense, Survey Linking, Bayesian SMC/HMC & Joint Mass
    m.add_function(wrap_pyfunction!(
        advanced::apply_eggl2020_debiasing_file,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(advanced::propagate_with_stt, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::transport_gaussian_stt, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::predict_radar, m)?)?;
    m.add_function(wrap_pyfunction!(
        advanced::differential_correction_extended,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(advanced::find_bplane_encounters, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::valsecchi_circles, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::lov_impact_probability, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::ensemble_impact_probability, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::palermo_scale, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::torino_scale, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::impact_energy_megatons, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::heliolinc_link_tracklets, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::smc_orbit_inversion, m)?)?;
    m.add_function(wrap_pyfunction!(advanced::hmc_orbit_sampler, m)?)?;
    m.add_function(wrap_pyfunction!(
        advanced::estimate_joint_asteroid_masses,
        m
    )?)?;

    Ok(())
}
