//! Joint multi-perturber, multi-test-asteroid Bayesian asteroid mass inversion
//! engine designed for Gaia DR4 close-encounter astrometry.
//!
//! Fits `M` global perturbing asteroid masses simultaneously across `K` independent
//! test asteroids using:
//!
//! 1. **Perturber Ephemeris Table** ([`PerturberEphemerisTable`]): propagates all `M`
//!    perturbers once with [`GaussRadau15`] under [`NBodyForceModel`] and caches their
//!    heliocentric trajectories in a zero-allocation quintic Hermite interpolation table
//!    (sub-millimeter accuracy and `C^2` continuity on a 1-day grid).
//! 2. **Joint Force Model** ([`JointPerturberForceModel`]): combines the background
//!    planetary + relativistic [`NBodyForceModel`] with the `M` massive perturbers at
//!    arbitrary trial masses `masses_solar: &[f64]`, providing exact analytical `da/dr`
//!    partials for variational equations.
//! 3. **Block-Arrow Schur-Complement Joint Levenberg-Marquardt**: solves the exact
//!    `(6K + M)`-dimensional joint MAP problem in `O(K)` time by evaluating per-asteroid
//!    residuals, state Jacobians (via chained 6x6 STMs), and mass Jacobians (via central
//!    finite differences) in parallel via `rayon`, eliminating all `6K` test-asteroid
//!    orbital states into an `M x M` Schur complement, enforcing positive physical masses
//!    and Nielsen (1999) gain-ratio damping. At convergence, the inverse undamped Schur
//!    complement yields the exact marginal `M x M` mass covariance matrix.
//! 4. **Multi-Chain Parallel Profiled Adaptive MCMC (RAM)**: runs `n_chains` independent
//!    Vihola (2012) Robust Adaptive Metropolis chains in parallel via `rayon` over
//!    `m in R_+^M`, evaluating the nonlinear N-body profiled log-posterior with 1-step
//!    Schur orbit re-centering around each asteroid's MAP and computing Gelman-Rubin
//!    split-`R_hat` diagnostics.

#![forbid(unsafe_code)]

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use statorb_core::constants::{wrap_pi, wrap_two_pi, GM_SUN, INV_C_DAY_AU, TWO_PI};
use statorb_core::{
    CartesianElements, Epoch, Frame, Mat3, Mat6, MatN, Result, StatOrbError, Vec3, Vec6,
};
use statorb_dynamics::{ForceConfig, ForceModel, GaussRadau15, NBodyForceModel, Propagator};
use statorb_ephem::{apply_solar_deflection, Body, ObserverState, PlanetaryEphemeris};
use statorb_io::{Observation, ObservationSet};

/// Default ephemeris grid spacing (days) for [`PerturberEphemerisTable`].
const DEFAULT_EPHEM_STEP_DAYS: f64 = 1.0;

/// Padding added to both ends of the perturber ephemeris table span (days).
const EPHEM_MARGIN_DAYS: f64 = 5.0;

/// IAS15 integrator tolerance used when building the once-per-run perturber ephemeris table.
const EPHEM_IAS15_EPSILON: f64 = 1e-11;

/// IAS15 integrator tolerance used for test-asteroid propagation (Rein & Spiegel 2015 default).
const ARC_IAS15_EPSILON: f64 = 1e-9;

/// Grid spacing (days) for the internal planetary ephemeris Hermite cache.
const PLANET_CACHE_STEP_DAYS: f64 = 0.5;

/// Default gravitational softening radius (AU) preventing singular division at zero distance.
const DEFAULT_SOFTENING_AU: f64 = 1e-9;

/// Target acceptance rate for Vihola (2012) Robust Adaptive Metropolis (RAM).
const RAM_TARGET_ACCEPTANCE: f64 = 0.234;

/// Diminishing adaptation exponent `gamma` in `(0.5, 1.0]` for RAM.
const RAM_GAMMA: f64 = 2.0 / 3.0;

// ---------------------------------------------------------------------------
// Public Data Structures
// ---------------------------------------------------------------------------

/// Specification of a single massive perturbing asteroid whose mass is inferred.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturberSpec {
    pub name: String,
    pub initial_state: CartesianElements,
    pub epoch: Epoch,
    pub initial_mass_solar: f64,
    pub prior_mass_mean: Option<f64>,
    pub prior_mass_sigma: Option<f64>,
}

/// Astrometric dataset and initial orbit state for a single test asteroid deflected by
/// one or more massive perturbers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TestAsteroidDataset {
    pub designation: String,
    pub initial_state: CartesianElements,
    pub epoch: Epoch,
    pub observations: ObservationSet,
    pub observers: Vec<ObserverState>,
}

/// Configuration for [`estimate_joint_asteroid_masses`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointMassConfig {
    pub force_config: ForceConfig,
    pub max_lm_iterations: usize,
    pub run_mcmc: bool,
    pub n_chains: usize,
    pub n_samples_per_chain: usize,
    pub n_burnin: usize,
    pub seed: u64,
    /// Apply the 1PN (PPN `gamma = 1`) solar gravitational light deflection of
    /// Klioner (2003) / IERS Conventions to every predicted `(RA, Dec)` via
    /// [`statorb_ephem::apply_solar_deflection`], the helper behind
    /// `compute_ephemeris_iterative(.., include_gr_deflection = true)`. The apparent direction
    /// moves away from the Sun by `2GM/(c^2 E) * |p x (e x q)| / (1 + q.e)`: ~4 mas for a
    /// distant source at 90 deg elongation (~2-3 mas for a main-belt asteroid), 1.75" at the
    /// solar limb. Set `false` for observations already corrected for solar light deflection.
    /// Defaults to `true` (also when absent from serialized configs).
    #[serde(default = "default_true")]
    pub solar_light_deflection: bool,
}

fn default_true() -> bool {
    true
}

impl Default for JointMassConfig {
    fn default() -> Self {
        Self {
            force_config: ForceConfig::default(),
            max_lm_iterations: 20,
            run_mcmc: true,
            n_chains: 4,
            n_samples_per_chain: 500,
            n_burnin: 200,
            seed: 42,
            solar_light_deflection: true,
        }
    }
}

/// Joint MAP and Bayesian MCMC posterior result from [`estimate_joint_asteroid_masses`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointMassResult {
    pub perturber_names: Vec<String>,
    pub map_masses_solar: Vec<f64>,
    pub map_mass_sigmas_solar: Vec<f64>,
    pub mass_covariance: Vec<Vec<f64>>,
    pub test_asteroid_states: Vec<CartesianElements>,
    pub per_asteroid_chi2: Vec<f64>,
    pub total_chi2: f64,
    pub reduced_chi2: f64,
    pub mcmc_mass_samples: Vec<Vec<f64>>,
    pub mcmc_mass_means: Vec<f64>,
    pub mcmc_mass_stds: Vec<f64>,
    pub r_hat: Vec<f64>,
    pub acceptance_rate: f64,
}

// ---------------------------------------------------------------------------
// Step 1: Perturber Ephemeris Table (Quintic Hermite on 1-day Grid)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct HermiteNode {
    pos: Vec3,
    vel: Vec3,
    acc: Vec3,
}

/// Precomputed heliocentric ephemeris table for `M` massive perturbers using
/// `C^2`-continuous quintic Hermite interpolation on a uniform time grid.
///
/// On a 1-day grid for main-belt orbits, quintic Hermite achieves sub-millimeter
/// interpolation accuracy with zero heap allocations on lookup.
#[derive(Debug, Clone)]
pub struct PerturberEphemerisTable {
    frame: Frame,
    t_start: Epoch,
    step_days: f64,
    n_nodes: usize,
    trajectories: Vec<Vec<HermiteNode>>,
}

impl PerturberEphemerisTable {
    /// Propagate all `M` perturbers once over `[t_min - margin, t_max + margin]` with
    /// [`GaussRadau15`] under [`NBodyForceModel`] (in parallel via `rayon`) and build
    /// the quintic Hermite interpolation table.
    pub fn build(
        perturbers: &[PerturberSpec],
        t_min: Epoch,
        t_max: Epoch,
        step_days: f64,
        frame: Frame,
        force_config: &ForceConfig,
        ephem: &dyn PlanetaryEphemeris,
    ) -> Result<Self> {
        if perturbers.is_empty() {
            return Err(StatOrbError::InsufficientData(
                "PerturberEphemerisTable requires at least one perturber".into(),
            ));
        }
        if !step_days.is_finite() || step_days <= 0.0 {
            return Err(StatOrbError::InvalidArgument(
                "ephemeris table step_days must be positive and finite".into(),
            ));
        }
        let span_raw = t_max.sub_days(t_min);
        if !span_raw.is_finite() || span_raw < 0.0 {
            return Err(StatOrbError::InvalidArgument(
                "invalid time span for PerturberEphemerisTable".into(),
            ));
        }

        let t_start = t_min.add_days(-EPHEM_MARGIN_DAYS);
        let total_span = span_raw + 2.0 * EPHEM_MARGIN_DAYS;
        let n_intervals = ((total_span / step_days).ceil() as usize).max(1);
        let n_nodes = n_intervals + 1;

        let trajectories: Result<Vec<Vec<HermiteNode>>> = perturbers
            .par_iter()
            .map(|p| {
                let bg = NBodyForceModel::new(ephem, force_config.clone(), frame);
                let prop = GaussRadau15::new(&bg).with_epsilon(EPHEM_IAS15_EPSILON);
                let init_state = rotate_cartesian(&p.initial_state, frame);

                let mut nodes = vec![
                    HermiteNode {
                        pos: Vec3::ZERO,
                        vel: Vec3::ZERO,
                        acc: Vec3::ZERO,
                    };
                    n_nodes
                ];

                let dt_epoch = p.epoch.sub_days(t_start);
                let split_idx = if dt_epoch <= 0.0 {
                    0usize
                } else {
                    ((dt_epoch / step_days).ceil() as usize).min(n_nodes)
                };

                // Forward sweep: split_idx .. n_nodes
                if split_idx < n_nodes {
                    let mut cur_state = init_state;
                    let mut cur_epoch = p.epoch;
                    for (idx, node) in nodes.iter_mut().enumerate().skip(split_idx) {
                        let target_epoch = t_start.add_days(idx as f64 * step_days);
                        let st = prop.propagate_state(&cur_state, cur_epoch, target_epoch)?;
                        let acc = bg.acceleration(target_epoch, st.pos, st.vel)?;
                        *node = HermiteNode {
                            pos: st.pos,
                            vel: st.vel,
                            acc,
                        };
                        cur_state = st;
                        cur_epoch = target_epoch;
                    }
                }

                // Backward sweep: (split_idx - 1) down to 0
                if split_idx > 0 {
                    let mut cur_state = init_state;
                    let mut cur_epoch = p.epoch;
                    for idx in (0..split_idx).rev() {
                        let target_epoch = t_start.add_days(idx as f64 * step_days);
                        let st = prop.propagate_state(&cur_state, cur_epoch, target_epoch)?;
                        let acc = bg.acceleration(target_epoch, st.pos, st.vel)?;
                        nodes[idx] = HermiteNode {
                            pos: st.pos,
                            vel: st.vel,
                            acc,
                        };
                        cur_state = st;
                        cur_epoch = target_epoch;
                    }
                }

                Ok(nodes)
            })
            .collect();

        Ok(Self {
            frame,
            t_start,
            step_days,
            n_nodes,
            trajectories: trajectories?,
        })
    }

    /// Number of perturbers stored in this table.
    #[inline]
    pub fn n_perturbers(&self) -> usize {
        self.trajectories.len()
    }

    /// Internal storage reference frame.
    #[inline]
    pub fn frame(&self) -> Frame {
        self.frame
    }

    /// Covered time span `(t_start, t_end)`.
    #[inline]
    pub fn time_span(&self) -> (Epoch, Epoch) {
        let t_end = self
            .t_start
            .add_days((self.n_nodes.saturating_sub(1)) as f64 * self.step_days);
        (self.t_start, t_end)
    }

    /// Zero-allocation quintic Hermite lookup of perturber `perturber_idx`'s
    /// heliocentric position at `epoch` in `frame`.
    #[inline]
    pub fn position(&self, perturber_idx: usize, epoch: Epoch, frame: Frame) -> Result<Vec3> {
        let traj = self.trajectories.get(perturber_idx).ok_or_else(|| {
            StatOrbError::InvalidArgument(format!(
                "perturber index {perturber_idx} out of bounds (M = {})",
                self.trajectories.len()
            ))
        })?;
        let max_dt = (self.n_nodes.saturating_sub(1)) as f64 * self.step_days;
        let dt = epoch.sub_days(self.t_start);
        if !dt.is_finite() || dt < -1e-9 || dt > max_dt + 1e-9 {
            return Err(StatOrbError::Ephemeris(format!(
                "epoch MJD {} outside perturber ephemeris table [{}, {}]",
                epoch.mjd_tt(),
                self.t_start.mjd_tt(),
                self.t_start.add_days(max_dt).mjd_tt()
            )));
        }
        let dt_clamped = dt.clamp(0.0, max_dt);
        let fidx = dt_clamped / self.step_days;
        let max_interval = self.n_nodes.saturating_sub(2);
        let idx = (fidx.floor() as usize).min(max_interval);
        let u = (fidx - idx as f64).clamp(0.0, 1.0);
        let h = self.step_days;
        let h2 = h * h;

        let n0 = traj[idx];
        let n1 = traj[idx + 1];

        let u2 = u * u;
        let u3 = u2 * u;
        let u4 = u3 * u;
        let u5 = u4 * u;

        let h00 = 1.0 - 10.0 * u3 + 15.0 * u4 - 6.0 * u5;
        let h10 = u - 6.0 * u3 + 8.0 * u4 - 3.0 * u5;
        let h20 = 0.5 * u2 - 1.5 * u3 + 1.5 * u4 - 0.5 * u5;
        let h01 = 10.0 * u3 - 15.0 * u4 + 6.0 * u5;
        let h11 = -4.0 * u3 + 7.0 * u4 - 3.0 * u5;
        let h21 = 0.5 * u3 - u4 + 0.5 * u5;

        let pos = n0.pos * h00
            + n0.vel * (h * h10)
            + n0.acc * (h2 * h20)
            + n1.pos * h01
            + n1.vel * (h * h11)
            + n1.acc * (h2 * h21);

        Ok(Frame::rotate_vec3(pos, self.frame, frame))
    }
}

// ---------------------------------------------------------------------------
// Step 2: Custom Joint Force Model
// ---------------------------------------------------------------------------

/// Heliocentric force model combining the background [`NBodyForceModel`] (Sun +
/// planets + 1PN GR + optional non-gravitational forces) with `M` massive perturbing
/// asteroids looked up from a [`PerturberEphemerisTable`] at arbitrary trial masses.
pub struct JointPerturberForceModel<'a> {
    bg: NBodyForceModel<'a>,
    table: &'a PerturberEphemerisTable,
    masses_solar: &'a [f64],
    softening_au: f64,
}

impl<'a> JointPerturberForceModel<'a> {
    /// Create a joint force model with default softening radius (`1e-9` AU).
    pub fn new(
        ephem: &'a dyn PlanetaryEphemeris,
        force_config: ForceConfig,
        frame: Frame,
        table: &'a PerturberEphemerisTable,
        masses_solar: &'a [f64],
    ) -> Result<Self> {
        if masses_solar.len() != table.n_perturbers() {
            return Err(StatOrbError::InvalidArgument(format!(
                "masses_solar length ({}) does not match perturber table count ({})",
                masses_solar.len(),
                table.n_perturbers()
            )));
        }
        Ok(Self {
            bg: NBodyForceModel::new(ephem, force_config, frame),
            table,
            masses_solar,
            softening_au: DEFAULT_SOFTENING_AU,
        })
    }

    /// Override the softening radius (AU) used for perturber third-body interactions.
    pub fn with_softening_au(mut self, softening_au: f64) -> Self {
        self.softening_au = softening_au.max(0.0);
        self
    }
}

impl ForceModel for JointPerturberForceModel<'_> {
    fn acceleration(&self, epoch: Epoch, pos: Vec3, vel: Vec3) -> Result<Vec3> {
        let mut a = self.bg.acceleration(epoch, pos, vel)?;
        let eps2 = self.softening_au * self.softening_au;
        let frame = self.bg.frame;

        for (j, &mass_solar) in self.masses_solar.iter().enumerate() {
            if mass_solar == 0.0 {
                continue;
            }
            let gm = mass_solar * GM_SUN;
            let rk = self.table.position(j, epoch, frame)?;
            let d = rk - pos;
            let dn2 = d.norm_sq() + eps2;
            let inv_d3 = 1.0 / (dn2 * dn2.sqrt()).max(1e-30);
            let rkn2 = rk.norm_sq();
            let inv_rk3 = 1.0 / (rkn2 * rkn2.sqrt()).max(1e-30);
            a += gm * (d * inv_d3 - rk * inv_rk3);
        }
        Ok(a)
    }

    fn acceleration_and_partials(
        &self,
        epoch: Epoch,
        pos: Vec3,
        vel: Vec3,
    ) -> Result<(Vec3, [[f64; 3]; 3], [[f64; 3]; 3])> {
        let (mut a, mut dr, dv) = self.bg.acceleration_and_partials(epoch, pos, vel)?;
        let eps2 = self.softening_au * self.softening_au;
        let frame = self.bg.frame;

        for (j, &mass_solar) in self.masses_solar.iter().enumerate() {
            if mass_solar == 0.0 {
                continue;
            }
            let gm = mass_solar * GM_SUN;
            let rk = self.table.position(j, epoch, frame)?;
            let d = rk - pos;
            let dn2 = d.norm_sq() + eps2;
            let dn = dn2.sqrt();
            let inv_d3 = 1.0 / (dn2 * dn).max(1e-30);
            let rkn2 = rk.norm_sq();
            let inv_rk3 = 1.0 / (rkn2 * rkn2.sqrt()).max(1e-30);
            a += gm * (d * inv_d3 - rk * inv_rk3);

            // da_j / dr = gm * (3 d d^T / d^5 - I / d^3)
            let c = 3.0 * gm * inv_d3 / dn2.max(1e-30);
            for i in 0..3 {
                for k in 0..3 {
                    dr[i][k] += c * d.0[i] * d.0[k];
                }
                dr[i][i] -= gm * inv_d3;
            }
        }
        Ok((a, dr, dv))
    }
}

// ---------------------------------------------------------------------------
// Astrometry, Preprocessed Observations & Sequential Arc Propagation
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct PreparedObservation {
    epoch: Epoch,
    ra_rad: f64,
    dec_rad: f64,
    obs_pos_eq: Vec3,
    sun_vel_eq: Vec3,
    weight: [[f64; 2]; 2],
}

#[derive(Debug, Clone)]
struct PreparedDataset {
    epoch: Epoch,
    frame: Frame,
    /// Active observations with `obs.epoch >= dataset.epoch`, ascending in time.
    forward: Vec<PreparedObservation>,
    /// Active observations with `obs.epoch < dataset.epoch`, descending in time.
    backward: Vec<PreparedObservation>,
    /// Apply solar GR light deflection to predicted directions.
    solar_light_deflection: bool,
}

impl PreparedDataset {
    fn from_dataset(ds: &TestAsteroidDataset, solar_light_deflection: bool) -> Result<Self> {
        let obs_list = &ds.observations.observations;
        if obs_list.len() != ds.observers.len() {
            return Err(StatOrbError::InvalidArgument(format!(
                "dataset '{}': observation count ({}) != observer count ({})",
                ds.designation,
                obs_list.len(),
                ds.observers.len()
            )));
        }

        let t0 = ds.epoch.mjd_tt();
        let mut forward = Vec::new();
        let mut backward = Vec::new();

        for (obs, observer) in obs_list.iter().zip(ds.observers.iter()) {
            if !obs.active {
                continue;
            }
            let weight = observation_weight(obs)?;
            let obs_pos_eq =
                Frame::rotate_vec3(observer.pos_helio, observer.frame, Frame::Equatorial);
            let sun_vel_eq =
                Frame::rotate_vec3(observer.sun_bary_vel, observer.frame, Frame::Equatorial);
            let prep = PreparedObservation {
                epoch: obs.epoch,
                ra_rad: obs.ra_rad,
                dec_rad: obs.dec_rad,
                obs_pos_eq,
                sun_vel_eq,
                weight,
            };
            if obs.epoch.mjd_tt() >= t0 {
                forward.push(prep);
            } else {
                backward.push(prep);
            }
        }

        if forward.len() + backward.len() < 3 {
            return Err(StatOrbError::InsufficientData(format!(
                "dataset '{}' has only {} active observations (minimum 3 required)",
                ds.designation,
                forward.len() + backward.len()
            )));
        }

        forward.sort_by(|a, b| a.epoch.mjd_tt().total_cmp(&b.epoch.mjd_tt()));
        backward.sort_by(|a, b| b.epoch.mjd_tt().total_cmp(&a.epoch.mjd_tt()));

        Ok(Self {
            epoch: ds.epoch,
            frame: ds.initial_state.frame,
            forward,
            backward,
            solar_light_deflection,
        })
    }

    #[inline]
    fn active_count(&self) -> usize {
        self.forward.len() + self.backward.len()
    }

    #[inline]
    fn iter_ordered(&self) -> impl Iterator<Item = &PreparedObservation> {
        self.forward.iter().chain(self.backward.iter())
    }
}

#[inline]
fn rotate_cartesian(state: &CartesianElements, to_frame: Frame) -> CartesianElements {
    CartesianElements::new(
        Frame::rotate_vec3(state.pos, state.frame, to_frame),
        Frame::rotate_vec3(state.vel, state.frame, to_frame),
        to_frame,
    )
}

#[inline]
fn frame_to_equatorial_mat(frame: Frame) -> Mat3 {
    match frame {
        Frame::Equatorial => Mat3::IDENTITY,
        Frame::Ecliptic => Frame::ecliptic_to_equatorial_mat(),
    }
}

#[inline]
fn radec_from_vector(rho: Vec3) -> (f64, f64) {
    let ra = wrap_two_pi(rho.y().atan2(rho.x()));
    let dec = (rho.z() / rho.norm()).clamp(-1.0, 1.0).asin();
    (ra, dec)
}

/// Observed `(RA, Dec)` of the light-time-corrected topocentric vector `rho_eq`, optionally
/// deflected by the Sun's gravity (Klioner 2003) with the emission-time heliocentric target
/// position `target_pos_eq` and the heliocentric observer position `obs_pos_eq` (equatorial).
#[inline]
fn observed_radec(
    rho_eq: Vec3,
    target_pos_eq: Vec3,
    obs_pos_eq: Vec3,
    solar_light_deflection: bool,
) -> (f64, f64) {
    if !solar_light_deflection {
        return radec_from_vector(rho_eq);
    }
    match rho_eq.normalized() {
        Ok(p) => radec_from_vector(apply_solar_deflection(p, target_pos_eq, obs_pos_eq)),
        Err(_) => radec_from_vector(rho_eq),
    }
}

#[inline]
fn sky_partials(rho: Vec3) -> [[f64; 3]; 2] {
    let (x, y, z) = (rho.x(), rho.y(), rho.z());
    let d2 = x * x + y * y;
    let d = d2.sqrt().max(1e-30);
    let r2 = (d2 + z * z).max(1e-30);
    let ca = 1.0 / (d * r2.sqrt());
    [
        [-y * ca, x * ca, 0.0],
        [-x * z / (r2 * d), -y * z / (r2 * d), d / r2],
    ]
}

#[inline]
fn sky_residual(obs: &PreparedObservation, ra: f64, dec: f64) -> [f64; 2] {
    [wrap_pi(obs.ra_rad - ra) * dec.cos(), obs.dec_rad - dec]
}

#[inline]
fn quad2(w: &[[f64; 2]; 2], r: &[f64; 2]) -> f64 {
    r[0] * (w[0][0] * r[0] + w[0][1] * r[1]) + r[1] * (w[1][0] * r[0] + w[1][1] * r[1])
}

fn observation_weight(obs: &Observation) -> Result<[[f64; 2]; 2]> {
    let sa = obs.sigma_ra_rad;
    let sd = obs.sigma_dec_rad;
    let c = obs.corr_ra_dec;
    if !sa.is_finite()
        || sa <= 0.0
        || !sd.is_finite()
        || sd <= 0.0
        || !c.is_finite()
        || c.abs() >= 1.0
    {
        return Err(StatOrbError::InvalidArgument(format!(
            "invalid astrometric uncertainty for observation at MJD {}",
            obs.epoch.mjd_tt()
        )));
    }
    let det = sa * sa * sd * sd * (1.0 - c * c);
    Ok([
        [sd * sd / det, -c * sa * sd / det],
        [-c * sa * sd / det, sa * sa / det],
    ])
}

/// Precomputed cubic Hermite cache of planetary heliocentric states over `[t_min, t_max]`
/// used internally during LM + MCMC to eliminate repeated Kepler/ELP evaluations inside IAS15.
struct CachedPlanetaryEphemeris<'a> {
    inner: &'a dyn PlanetaryEphemeris,
    frame: Frame,
    t_start: Epoch,
    step_days: f64,
    n_nodes: usize,
    bodies: Vec<Body>,
    /// `states[body_slot][node_idx] = (pos, vel)` in `self.frame`.
    states: Vec<Vec<(Vec3, Vec3)>>,
}

impl<'a> CachedPlanetaryEphemeris<'a> {
    fn build(
        inner: &'a dyn PlanetaryEphemeris,
        bodies_in: &[Body],
        t_min: Epoch,
        t_max: Epoch,
        step_days: f64,
        frame: Frame,
    ) -> Result<Self> {
        let t_start = t_min.add_days(-EPHEM_MARGIN_DAYS);
        let total_span = t_max.sub_days(t_min).max(0.0) + 2.0 * EPHEM_MARGIN_DAYS;
        let n_intervals = ((total_span / step_days).ceil() as usize).max(1);
        let n_nodes = n_intervals + 1;

        let mut bodies = Vec::new();
        for &b in bodies_in {
            if b != Body::Sun && !bodies.contains(&b) {
                bodies.push(b);
            }
        }

        let mut states = Vec::with_capacity(bodies.len());
        for &body in &bodies {
            let mut nodes = Vec::with_capacity(n_nodes);
            for i in 0..n_nodes {
                let ep = t_start.add_days(i as f64 * step_days);
                let st = inner.body_state_heliocentric(body, ep, frame)?;
                nodes.push((st.pos(), st.vel()));
            }
            states.push(nodes);
        }

        Ok(Self {
            inner,
            frame,
            t_start,
            step_days,
            n_nodes,
            bodies,
            states,
        })
    }
}

impl PlanetaryEphemeris for CachedPlanetaryEphemeris<'_> {
    fn body_state_heliocentric(&self, body: Body, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        let Some(slot) = self.bodies.iter().position(|&b| b == body) else {
            return self.inner.body_state_heliocentric(body, epoch, frame);
        };
        let max_dt = (self.n_nodes.saturating_sub(1)) as f64 * self.step_days;
        let dt = epoch.sub_days(self.t_start);
        if !dt.is_finite() || dt < -1e-9 || dt > max_dt + 1e-9 {
            return self.inner.body_state_heliocentric(body, epoch, frame);
        }
        let dt_clamped = dt.clamp(0.0, max_dt);
        let fidx = dt_clamped / self.step_days;
        let max_interval = self.n_nodes.saturating_sub(2);
        let idx = (fidx.floor() as usize).min(max_interval);
        let u = (fidx - idx as f64).clamp(0.0, 1.0);
        let h = self.step_days;

        let (p0, v0) = self.states[slot][idx];
        let (p1, v1) = self.states[slot][idx + 1];

        let u2 = u * u;
        let u3 = u2 * u;

        let h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
        let h10 = u3 - 2.0 * u2 + u;
        let h01 = -2.0 * u3 + 3.0 * u2;
        let h11 = u3 - u2;

        let pos = p0 * h00 + v0 * (h * h10) + p1 * h01 + v1 * (h * h11);

        let dh00 = (6.0 * u2 - 6.0 * u) / h;
        let dh10 = 3.0 * u2 - 4.0 * u + 1.0;
        let dh01 = (-6.0 * u2 + 6.0 * u) / h;
        let dh11 = 3.0 * u2 - 2.0 * u;

        let vel = p0 * dh00 + v0 * dh10 + p1 * dh01 + v1 * dh11;

        let pos_out = Frame::rotate_vec3(pos, self.frame, frame);
        let vel_out = Frame::rotate_vec3(vel, self.frame, frame);
        Ok(Vec6::from_pos_vel(pos_out, vel_out))
    }

    fn sun_state_barycentric(&self, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        self.inner.sun_state_barycentric(epoch, frame)
    }
}

/// Sequentially predict `(ra, dec)` for all observations in `prepared` (forward then backward)
/// in a single O(arc-length) pass without STM integration, using analytic 2nd-order Taylor
/// light-time correction (accurate to `O(tau^3) ~ 1e-13 AU`).
fn predict_arc_sky(
    state0: &CartesianElements,
    prepared: &PreparedDataset,
    force: &dyn ForceModel,
    prop: &dyn Propagator,
) -> Result<Vec<(f64, f64)>> {
    let mut out = Vec::with_capacity(prepared.active_count());

    for branch in [&prepared.forward, &prepared.backward] {
        let mut cur_state = *state0;
        let mut cur_epoch = prepared.epoch;
        for obs in branch {
            let st_obs = prop.propagate_state(&cur_state, cur_epoch, obs.epoch)?;
            cur_state = st_obs;
            cur_epoch = obs.epoch;

            let acc = force.acceleration(obs.epoch, st_obs.pos, st_obs.vel)?;
            let mut tau = 0.0;
            let mut rho_vec = Vec3::ZERO;
            let mut pos_eq = Vec3::ZERO;
            for _ in 0..8 {
                let pos_emit = st_obs.pos - st_obs.vel * tau + acc * (0.5 * tau * tau);
                pos_eq = Frame::rotate_vec3(pos_emit, st_obs.frame, Frame::Equatorial);
                rho_vec = pos_eq - obs.sun_vel_eq * tau - obs.obs_pos_eq;
                let tau_new = rho_vec.norm() * INV_C_DAY_AU;
                if (tau_new - tau).abs() < 1e-14 {
                    break;
                }
                tau = tau_new;
            }
            let rho = rho_vec.norm();
            if !rho.is_finite() || rho <= 1e-12 {
                return Err(StatOrbError::Singular(
                    "degenerate zero topocentric distance in joint mass prediction".into(),
                ));
            }
            out.push(observed_radec(
                rho_vec,
                pos_eq,
                obs.obs_pos_eq,
                prepared.solar_light_deflection,
            ));
        }
    }

    Ok(out)
}

/// Predicted topocentric `(RA, Dec)` and its `2x6` sky-plane state Jacobian.
type SkyAndJacobian = (f64, f64, [[f64; 6]; 2]);

/// Sequentially predict `(ra, dec, H_x)` for all observations in `prepared` (forward then
/// backward), chaining exact 6x6 State Transition Matrices and including light-time feedback.
fn predict_arc_sky_and_jacobians(
    state0: &CartesianElements,
    prepared: &PreparedDataset,
    force: &dyn ForceModel,
    prop: &dyn Propagator,
) -> Result<Vec<SkyAndJacobian>> {
    let mut out = Vec::with_capacity(prepared.active_count());

    for branch in [&prepared.forward, &prepared.backward] {
        let mut cur_state = *state0;
        let mut cur_epoch = prepared.epoch;
        let mut cur_phi = Mat6::IDENTITY;

        for obs in branch {
            let (st_obs, phi_step) = prop.propagate_with_stm(&cur_state, cur_epoch, obs.epoch)?;
            cur_phi = phi_step.mul_mat(cur_phi);
            cur_state = st_obs;
            cur_epoch = obs.epoch;

            let (acc, dr_obs, _) =
                force.acceleration_and_partials(obs.epoch, st_obs.pos, st_obs.vel)?;
            let rot = frame_to_equatorial_mat(st_obs.frame);
            let mut tau = 0.0;
            let mut rho = Vec3::ZERO;
            let mut pos_eq = Vec3::ZERO;
            for _ in 0..8 {
                let pos_emit = st_obs.pos - st_obs.vel * tau + acc * (0.5 * tau * tau);
                pos_eq = rot.mul_vec(pos_emit);
                rho = pos_eq - obs.sun_vel_eq * tau - obs.obs_pos_eq;
                let tau_new = rho.norm() * INV_C_DAY_AU;
                if (tau_new - tau).abs() < 1e-14 {
                    tau = tau_new;
                    break;
                }
                tau = tau_new;
            }
            let rho_norm = rho.norm();
            if !rho_norm.is_finite() || rho_norm <= 1e-12 {
                return Err(StatOrbError::Singular(
                    "degenerate zero topocentric distance in joint mass Jacobian".into(),
                ));
            }
            // The deflection (<= ~1e-8 rad away from the Sun) is applied to the predicted
            // direction only; its derivative changes the geometric Jacobian by a relative
            // ~1e-8 and is neglected.
            let (ra, dec) =
                observed_radec(rho, pos_eq, obs.obs_pos_eq, prepared.solar_light_deflection);

            let vel_emit = st_obs.vel - acc * tau;
            let vel_eq = rot.mul_vec(vel_emit);

            // Position rows of Phi(t_emit, t_0) = [I + 0.5*tau^2*(da/dr), -tau*I] * cur_phi
            let half_tau2 = 0.5 * tau * tau;
            let mut phi_r = [[0.0; 6]; 3];
            for i in 0..3 {
                for j in 0..6 {
                    let da_phi_r = dr_obs[i][0] * cur_phi.0[0][j]
                        + dr_obs[i][1] * cur_phi.0[1][j]
                        + dr_obs[i][2] * cur_phi.0[2][j];
                    phi_r[i][j] =
                        cur_phi.0[i][j] - tau * cur_phi.0[3 + i][j] + half_tau2 * da_phi_r;
                }
            }

            let mut p = [[0.0; 6]; 3];
            for i in 0..3 {
                for j in 0..6 {
                    p[i][j] = (0..3).map(|k| rot.0[i][k] * phi_r[k][j]).sum();
                }
            }
            let vel_bary = vel_eq + obs.sun_vel_eq;
            let u = rho / rho_norm;
            let denom = 1.0 + u.dot(vel_bary) * INV_C_DAY_AU;
            for j in 0..6 {
                let q = (u.x() * p[0][j] + u.y() * p[1][j] + u.z() * p[2][j]) / denom;
                for i in 0..3 {
                    p[i][j] -= vel_bary.0[i] * q * INV_C_DAY_AU;
                }
            }

            let a_sky = sky_partials(rho);
            let mut h = [[0.0; 6]; 2];
            for i in 0..2 {
                for j in 0..6 {
                    h[i][j] = (0..3).map(|k| a_sky[i][k] * p[k][j]).sum();
                }
            }
            out.push((ra, dec, h));
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Scale-Aware Linear Algebra Helpers (Zero Panics, High Conditioning)
// ---------------------------------------------------------------------------

/// Solve `A * x = b` for a 6x6 matrix with diagonal equilibration + partial pivoting.
fn solve_6x6_equilibrated(a_in: &Mat6, b_in: Vec6) -> Result<Vec6> {
    let mut scale = [1.0; 6];
    for (i, scale_i) in scale.iter_mut().enumerate() {
        let mut row_max = 0.0_f64;
        for &val in &a_in.0[i] {
            row_max = row_max.max(val.abs());
        }
        if !row_max.is_finite() || row_max == 0.0 {
            return Err(StatOrbError::Singular(
                "zero or non-finite row in 6x6 normal matrix".into(),
            ));
        }
        *scale_i = 1.0 / row_max;
    }

    let mut a = [[0.0; 6]; 6];
    let mut rhs = [0.0; 6];
    for i in 0..6 {
        for j in 0..6 {
            a[i][j] = a_in.0[i][j] * scale[i];
        }
        rhs[i] = b_in.0[i] * scale[i];
    }

    for col in 0..6 {
        let mut pivot_row = col;
        let mut max_val = a[col][col].abs();
        for (row, r) in a.iter().enumerate().skip(col + 1) {
            if r[col].abs() > max_val {
                max_val = r[col].abs();
                pivot_row = row;
            }
        }
        if !max_val.is_finite() || max_val < 1e-15 {
            return Err(StatOrbError::Singular(
                "singular 6x6 normal matrix in Schur elimination".into(),
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            rhs.swap(col, pivot_row);
        }
        let piv = a[col][col];
        for row in (col + 1)..6 {
            let factor = a[row][col] / piv;
            a[row][col] = 0.0;
            for k in (col + 1)..6 {
                a[row][k] -= factor * a[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = [0.0; 6];
    for i in (0..6).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..6 {
            sum -= a[i][j] * x[j];
        }
        x[i] = sum / a[i][i];
        if !x[i].is_finite() {
            return Err(StatOrbError::Singular(
                "non-finite solution in 6x6 back-substitution".into(),
            ));
        }
    }
    Ok(Vec6(x))
}

/// Invert a symmetric 6x6 matrix using row equilibration and Gauss-Jordan elimination.
fn invert_6x6_equilibrated(a_in: &Mat6) -> Result<Mat6> {
    let mut cols = [[0.0; 6]; 6];
    for j in 0..6 {
        let mut ej = [0.0; 6];
        ej[j] = 1.0;
        let x = solve_6x6_equilibrated(a_in, Vec6(ej))?;
        for i in 0..6 {
            cols[i][j] = x.0[i];
        }
    }
    // Symmetrize inverse for numerical hygiene.
    for i in 0..6 {
        for j in (i + 1)..6 {
            let v = 0.5 * (cols[i][j] + cols[j][i]);
            cols[i][j] = v;
            cols[j][i] = v;
        }
    }
    Ok(Mat6(cols))
}

/// Solve `A * x = b` for an `M x M` matrix with row equilibration and partial pivoting.
fn solve_nxn_equilibrated(a_in: &MatN, b_in: &[f64]) -> Result<Vec<f64>> {
    let n = a_in.n;
    if b_in.len() != n {
        return Err(StatOrbError::InvalidArgument(
            "dimension mismatch in solve_nxn_equilibrated".into(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut a = vec![0.0; n * n];
    let mut rhs = vec![0.0; n];
    for i in 0..n {
        let mut row_max = 0.0_f64;
        for j in 0..n {
            row_max = row_max.max(a_in.get(i, j).abs());
        }
        if !row_max.is_finite() || row_max == 0.0 {
            return Err(StatOrbError::Singular(
                "zero or non-finite row in Schur complement matrix".into(),
            ));
        }
        let s = 1.0 / row_max;
        for j in 0..n {
            a[i * n + j] = a_in.get(i, j) * s;
        }
        rhs[i] = b_in[i] * s;
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_val {
                max_val = v;
                pivot_row = row;
            }
        }
        if !max_val.is_finite() || max_val < 1e-15 {
            return Err(StatOrbError::Singular(
                "singular Schur complement matrix".into(),
            ));
        }
        if pivot_row != col {
            for k in 0..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            rhs.swap(col, pivot_row);
        }
        let piv = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / piv;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        x[i] = sum / a[i * n + i];
        if !x[i].is_finite() {
            return Err(StatOrbError::Singular(
                "non-finite solution in Schur complement solve".into(),
            ));
        }
    }
    Ok(x)
}

/// Invert a symmetric `M x M` matrix with equilibration and symmetrization.
fn invert_nxn_equilibrated(a_in: &MatN) -> Result<MatN> {
    let n = a_in.n;
    let mut inv = MatN::zeros(n);
    let mut rhs = vec![0.0; n];
    for j in 0..n {
        rhs.fill(0.0);
        rhs[j] = 1.0;
        let col = solve_nxn_equilibrated(a_in, &rhs)?;
        for (i, &val) in col.iter().enumerate() {
            inv.set(i, j, val);
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (inv.get(i, j) + inv.get(j, i));
            inv.set(i, j, v);
            inv.set(j, i, v);
        }
    }
    Ok(inv)
}

/// Symmetrized Cholesky decomposition with gentle diagonal jitter fallback.
fn cholesky_with_jitter(cov: &MatN) -> Result<MatN> {
    let n = cov.n;
    let mut sym = MatN::zeros(n);
    for i in 0..n {
        for j in 0..=i {
            let v = 0.5 * (cov.get(i, j) + cov.get(j, i));
            sym.set(i, j, v);
            sym.set(j, i, v);
        }
    }
    if let Ok(l) = sym.cholesky() {
        return Ok(l);
    }
    for p in -12..=0 {
        let rel = 10.0_f64.powi(p);
        let mut reg = sym.clone();
        for i in 0..n {
            let base = sym.get(i, i).abs().max(1e-12);
            reg.set(i, i, sym.get(i, i) + rel * base);
        }
        if let Ok(l) = reg.cholesky() {
            return Ok(l);
        }
    }
    Err(StatOrbError::Singular(
        "marginal mass covariance is not positive definite".into(),
    ))
}

/// In-place `O(M^2)` Cholesky rank-1 update (`sign = +1.0`) or downdate (`sign = -1.0`):
/// computes `L_new` such that `L_new L_new^T = L L^T + sign * v v^T`.
fn cholesky_rank1_update(l: &mut MatN, v: &[f64], sign: f64) -> bool {
    let n = l.n;
    if v.len() != n {
        return false;
    }
    let mut l_new = l.clone();
    let mut x = v.to_vec();

    for k in 0..n {
        let lkk = l_new.get(k, k);
        if !lkk.is_finite() || lkk <= 1e-30 {
            return false;
        }
        let r_sq = lkk * lkk + sign * x[k] * x[k];
        if !r_sq.is_finite() || r_sq <= 1e-30 {
            return false;
        }
        let r = r_sq.sqrt();
        let c = r / lkk;
        let s = x[k] / lkk;
        l_new.set(k, k, r);
        for (i, xi) in x.iter_mut().enumerate().take(n).skip(k + 1) {
            let lik = (l_new.get(i, k) + sign * s * *xi) / c;
            *xi = c * *xi - s * lik;
            l_new.set(i, k, lik);
        }
    }
    *l = l_new;
    true
}

#[inline]
fn lower_mat_mul_vec(l: &MatN, u: &[f64]) -> Vec<f64> {
    let n = l.n;
    let mut out = vec![0.0; n];
    for (i, out_i) in out.iter_mut().enumerate().take(n) {
        let mut s = 0.0;
        for (j, &uj) in u.iter().enumerate().take(i + 1) {
            s += l.get(i, j) * uj;
        }
        *out_i = s;
    }
    out
}

#[inline]
fn sample_standard_normal<R: Rng>(rng: &mut R) -> f64 {
    let u1: f64 = rng.random::<f64>().clamp(f64::MIN_POSITIVE, 1.0 - 1e-16);
    let u2: f64 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (TWO_PI * u2).cos()
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------------
// Step 3: Per-Asteroid Linearization & Block-Arrow Schur-Complement LM
// ---------------------------------------------------------------------------

struct AsteroidLinearization {
    a_mat: Mat6,
    /// `b_cols[j]` is column `j` of `B_k = J_{x,k}^T W_k J_{m_scaled,k}` (length `M`).
    b_cols: Vec<Vec6>,
    /// `c_mat = J_{m_scaled,k}^T W_k J_{m_scaled,k}` (`M x M`).
    c_mat: MatN,
    g_x: Vec6,
    g_m: Vec<f64>,
    chi2: f64,
    /// Cached per-observation state Jacobians (only populated when `save_jac_x == true`).
    jac_x: Vec<[[f64; 6]; 2]>,
}

#[allow(clippy::too_many_arguments)]
fn linearize_asteroid(
    state: &CartesianElements,
    prepared: &PreparedDataset,
    masses_solar: &[f64],
    mass_scales: &[f64],
    force_config: &ForceConfig,
    ephem: &dyn PlanetaryEphemeris,
    table: &PerturberEphemerisTable,
    save_jac_x: bool,
) -> Result<AsteroidLinearization> {
    let m = masses_solar.len();
    let n_obs = prepared.active_count();

    // Baseline sky predictions + 2x6 state Jacobians via chained STMs.
    let base_force = JointPerturberForceModel::new(
        ephem,
        force_config.clone(),
        prepared.frame,
        table,
        masses_solar,
    )?;
    let base_prop = GaussRadau15::new(&base_force)
        .with_epsilon(ARC_IAS15_EPSILON)
        .with_initial_dt(5.0);
    let base_preds = predict_arc_sky_and_jacobians(state, prepared, &base_force, &base_prop)?;

    // Central finite-difference mass Jacobians in scaled mass coordinates m_tilde = m / s.
    // Stored as `j_m[obs_idx][j] = [d(ra*cos(dec))/d(m_tilde_j), d(dec)/d(m_tilde_j)]`.
    let mut j_m: Vec<Vec<[f64; 2]>> = vec![vec![[0.0; 2]; m]; n_obs];
    let mut trial_masses = masses_solar.to_vec();

    for j in 0..m {
        let mj = masses_solar[j];
        let sj = mass_scales[j];
        let dm = 0.02 * mj.max(sj);

        trial_masses[j] = mj + dm;
        let plus_force = JointPerturberForceModel::new(
            ephem,
            force_config.clone(),
            prepared.frame,
            table,
            &trial_masses,
        )?;
        let plus_prop = GaussRadau15::new(&plus_force)
            .with_epsilon(ARC_IAS15_EPSILON)
            .with_initial_dt(5.0);
        let preds_plus = predict_arc_sky(state, prepared, &plus_force, &plus_prop)?;

        trial_masses[j] = mj - dm;
        let minus_force = JointPerturberForceModel::new(
            ephem,
            force_config.clone(),
            prepared.frame,
            table,
            &trial_masses,
        )?;
        let minus_prop = GaussRadau15::new(&minus_force)
            .with_epsilon(ARC_IAS15_EPSILON)
            .with_initial_dt(5.0);
        let preds_minus = predict_arc_sky(state, prepared, &minus_force, &minus_prop)?;

        trial_masses[j] = mj;

        let factor = sj / (2.0 * dm);
        for i in 0..n_obs {
            let dec0_cos = base_preds[i].1.cos();
            let dra = wrap_pi(preds_plus[i].0 - preds_minus[i].0) * dec0_cos * factor;
            let ddec = (preds_plus[i].1 - preds_minus[i].1) * factor;
            j_m[i][j] = [dra, ddec];
        }
    }

    let mut a_mat = Mat6::ZERO;
    let mut b_cols = vec![Vec6::ZERO; m];
    let mut c_mat = MatN::zeros(m);
    let mut g_x = Vec6::ZERO;
    let mut g_m = vec![0.0; m];
    let mut chi2 = 0.0;
    let mut jac_x = if save_jac_x {
        Vec::with_capacity(n_obs)
    } else {
        Vec::new()
    };

    for (i, obs) in prepared.iter_ordered().enumerate() {
        let (ra, dec, hx) = base_preds[i];
        let resid = sky_residual(obs, ra, dec);
        let w = &obs.weight;
        chi2 += quad2(w, &resid);

        if save_jac_x {
            jac_x.push(hx);
        }

        // w_r = W * resid
        let wr0 = w[0][0] * resid[0] + w[0][1] * resid[1];
        let wr1 = w[1][0] * resid[0] + w[1][1] * resid[1];

        // A_k += H_x^T W H_x, g_{x,k} += H_x^T W resid
        let mut whx = [[0.0; 6]; 2];
        for col in 0..6 {
            whx[0][col] = w[0][0] * hx[0][col] + w[0][1] * hx[1][col];
            whx[1][col] = w[1][0] * hx[0][col] + w[1][1] * hx[1][col];
            g_x.0[col] += hx[0][col] * wr0 + hx[1][col] * wr1;
        }
        for r in 0..6 {
            for c in 0..6 {
                a_mat.0[r][c] += hx[0][r] * whx[0][c] + hx[1][r] * whx[1][c];
            }
        }

        // Precompute W * J_m for this observation
        let mut wjm = vec![[0.0; 2]; m];
        for j in 0..m {
            let jm_j = j_m[i][j];
            wjm[j][0] = w[0][0] * jm_j[0] + w[0][1] * jm_j[1];
            wjm[j][1] = w[1][0] * jm_j[0] + w[1][1] * jm_j[1];
            g_m[j] += jm_j[0] * wr0 + jm_j[1] * wr1;
        }

        // B_k += H_x^T W J_m
        for j in 0..m {
            for r in 0..6 {
                b_cols[j].0[r] += hx[0][r] * wjm[j][0] + hx[1][r] * wjm[j][1];
            }
        }

        // C_k += J_m^T W J_m
        for (r, &jm_r) in j_m[i].iter().enumerate() {
            for (c, &wjm_c) in wjm.iter().enumerate() {
                let val = c_mat.get(r, c) + jm_r[0] * wjm_c[0] + jm_r[1] * wjm_c[1];
                c_mat.set(r, c, val);
            }
        }
    }

    Ok(AsteroidLinearization {
        a_mat,
        b_cols,
        c_mat,
        g_x,
        g_m,
        chi2,
        jac_x,
    })
}

fn evaluate_asteroid_chi2(
    state: &CartesianElements,
    prepared: &PreparedDataset,
    masses_solar: &[f64],
    force_config: &ForceConfig,
    ephem: &dyn PlanetaryEphemeris,
    table: &PerturberEphemerisTable,
) -> Result<f64> {
    let force = JointPerturberForceModel::new(
        ephem,
        force_config.clone(),
        prepared.frame,
        table,
        masses_solar,
    )?;
    let prop = GaussRadau15::new(&force)
        .with_epsilon(ARC_IAS15_EPSILON)
        .with_initial_dt(5.0);
    let preds = predict_arc_sky(state, prepared, &force, &prop)?;

    let mut chi2 = 0.0;
    for (i, obs) in prepared.iter_ordered().enumerate() {
        let (ra, dec) = preds[i];
        let resid = sky_residual(obs, ra, dec);
        chi2 += quad2(&obs.weight, &resid);
    }
    Ok(chi2)
}

/// Perform up to 4 fast 6D orbit-only LM steps for a single test asteroid (holding
/// perturber masses fixed) so perturbed initial states enter the linear regime before
/// joint Schur-complement mass-orbit estimation.
fn prealign_asteroid_orbit(
    initial_state: &CartesianElements,
    prepared: &PreparedDataset,
    masses_solar: &[f64],
    force_config: &ForceConfig,
    ephem: &dyn PlanetaryEphemeris,
    table: &PerturberEphemerisTable,
) -> Result<CartesianElements> {
    let force = JointPerturberForceModel::new(
        ephem,
        force_config.clone(),
        prepared.frame,
        table,
        masses_solar,
    )?;
    let prop = GaussRadau15::new(&force)
        .with_epsilon(ARC_IAS15_EPSILON)
        .with_initial_dt(5.0);

    let mut state = *initial_state;
    let mut lambda = 1e-4_f64;

    for _ in 0..4 {
        let preds = predict_arc_sky_and_jacobians(&state, prepared, &force, &prop)?;
        let mut a_mat = Mat6::ZERO;
        let mut g_x = Vec6::ZERO;
        let mut cur_chi2 = 0.0;

        for (i, obs) in prepared.iter_ordered().enumerate() {
            let (ra, dec, hx) = preds[i];
            let resid = sky_residual(obs, ra, dec);
            let w = &obs.weight;
            cur_chi2 += quad2(w, &resid);
            let wr0 = w[0][0] * resid[0] + w[0][1] * resid[1];
            let wr1 = w[1][0] * resid[0] + w[1][1] * resid[1];
            let mut whx = [[0.0; 6]; 2];
            for col in 0..6 {
                whx[0][col] = w[0][0] * hx[0][col] + w[0][1] * hx[1][col];
                whx[1][col] = w[1][0] * hx[0][col] + w[1][1] * hx[1][col];
                g_x.0[col] += hx[0][col] * wr0 + hx[1][col] * wr1;
            }
            for r in 0..6 {
                for c in 0..6 {
                    a_mat.0[r][c] += hx[0][r] * whx[0][c] + hx[1][r] * whx[1][c];
                }
            }
        }

        let mut accepted = false;
        let mut step_norm = 0.0;
        for _ in 0..8 {
            let mut a_damped = a_mat;
            for i in 0..6 {
                a_damped.0[i][i] += lambda * a_mat.0[i][i].abs().max(1e-12);
            }
            let Ok(dx) = solve_6x6_equilibrated(&a_damped, g_x) else {
                lambda *= 10.0;
                continue;
            };
            let cand = add_state_delta(&state, dx);
            let Ok(cand_preds) = predict_arc_sky(&cand, prepared, &force, &prop) else {
                lambda *= 10.0;
                continue;
            };
            let mut cand_chi2 = 0.0;
            for (i, obs) in prepared.iter_ordered().enumerate() {
                let (ra, dec) = cand_preds[i];
                let resid = sky_residual(obs, ra, dec);
                cand_chi2 += quad2(&obs.weight, &resid);
            }
            if cand_chi2.is_finite() && cand_chi2 < cur_chi2 {
                state = cand;
                step_norm = dx.norm();
                lambda = (lambda * 0.3).max(1e-10);
                accepted = true;
                break;
            }
            lambda *= 10.0;
        }
        if !accepted || step_norm < 1e-10 {
            break;
        }
    }

    Ok(state)
}

#[derive(Debug, Clone, Copy)]
struct MassPrior {
    mean_solar: f64,
    sigma_solar: f64,
}

fn prior_chi2(masses_solar: &[f64], priors: &[Option<MassPrior>]) -> f64 {
    let mut sum = 0.0;
    for (&m, prior_opt) in masses_solar.iter().zip(priors.iter()) {
        if let Some(p) = prior_opt {
            let z = (m - p.mean_solar) / p.sigma_solar;
            sum += z * z;
        }
    }
    sum
}

#[inline]
fn add_state_delta(state: &CartesianElements, delta: Vec6) -> CartesianElements {
    CartesianElements::new(
        Vec3::new(
            state.pos.x() + delta.0[0],
            state.pos.y() + delta.0[1],
            state.pos.z() + delta.0[2],
        ),
        Vec3::new(
            state.vel.x() + delta.0[3],
            state.vel.y() + delta.0[4],
            state.vel.z() + delta.0[5],
        ),
        state.frame,
    )
}

/// Assemble and solve one damped block-arrow Schur-complement LM step.
/// Returns `(delta_m_scaled, delta_x_all, predicted_decrease)`.
fn solve_schur_lm_step(
    lins: &[AsteroidLinearization],
    masses_solar: &[f64],
    mass_scales: &[f64],
    priors: &[Option<MassPrior>],
    lambda: f64,
) -> Result<(Vec<f64>, Vec<Vec6>, f64)> {
    let m = masses_solar.len();
    let k_count = lins.len();

    let mut schur = MatN::zeros(m);
    let mut g_schur = vec![0.0; m];
    let mut g_m_total = vec![0.0; m];

    // Store per-asteroid Y_k = (A_k + lambda D_{x,k})^{-1} B_k and z_k = (A_k + lambda D_{x,k})^{-1} g_{x,k}
    // along with D_{x,k} diagonals for exact Nielsen predicted decrease computation.
    let mut y_all: Vec<Vec<Vec6>> = Vec::with_capacity(k_count);
    let mut z_all: Vec<Vec6> = Vec::with_capacity(k_count);
    let mut dx_diag_all: Vec<[f64; 6]> = Vec::with_capacity(k_count);

    for lin in lins {
        let mut a_damped = lin.a_mat;
        let mut d_x = [0.0; 6];
        for i in 0..6 {
            let di = lin.a_mat.0[i][i].abs().max(1e-12);
            d_x[i] = di;
            a_damped.0[i][i] += lambda * di;
        }

        let z_k = solve_6x6_equilibrated(&a_damped, lin.g_x)?;
        let mut y_k = Vec::with_capacity(m);
        for &b_col in &lin.b_cols {
            y_k.push(solve_6x6_equilibrated(&a_damped, b_col)?);
        }

        // Accumulate Schur complement: S += C_k - B_k^T Y_k, g_S += g_{m,k} - B_k^T z_k
        for r in 0..m {
            g_m_total[r] += lin.g_m[r];
            g_schur[r] += lin.g_m[r] - lin.b_cols[r].dot(z_k);
            for (c, &y_kc) in y_k.iter().enumerate() {
                let val = schur.get(r, c) + lin.c_mat.get(r, c) - lin.b_cols[r].dot(y_kc);
                schur.set(r, c, val);
            }
        }

        y_all.push(y_k);
        z_all.push(z_k);
        dx_diag_all.push(d_x);
    }

    // Add Gaussian mass priors in scaled coordinates.
    for j in 0..m {
        if let Some(p) = priors[j] {
            let s_j = mass_scales[j];
            let sigma_scaled = p.sigma_solar / s_j;
            let inv_var = 1.0 / (sigma_scaled * sigma_scaled);
            let prior_grad = ((p.mean_solar - masses_solar[j]) / s_j) * inv_var;
            schur.set(j, j, schur.get(j, j) + inv_var);
            g_schur[j] += prior_grad;
            g_m_total[j] += prior_grad;
        }
    }

    // Symmetrize Schur complement and apply Marquardt damping on mass diagonal.
    let mut d_m = vec![0.0; m];
    for (i, d_mi) in d_m.iter_mut().enumerate() {
        for j in (i + 1)..m {
            let v = 0.5 * (schur.get(i, j) + schur.get(j, i));
            schur.set(i, j, v);
            schur.set(j, i, v);
        }
        let diag_i = schur.get(i, i).abs().max(1e-12);
        *d_mi = diag_i;
        schur.set(i, i, schur.get(i, i) + lambda * diag_i);
    }

    let delta_m_scaled = solve_nxn_equilibrated(&schur, &g_schur)?;

    // Back-substitute delta_x_k = z_k - Y_k * delta_m_scaled and compute exact predicted decrease.
    let mut delta_x_all = Vec::with_capacity(k_count);
    let mut pred_decrease = 0.0;
    for k in 0..k_count {
        let mut dx = z_all[k].0;
        for j in 0..m {
            let dm_j = delta_m_scaled[j];
            for i in 0..6 {
                dx[i] -= y_all[k][j].0[i] * dm_j;
            }
        }
        let dx_vec = Vec6(dx);
        for i in 0..6 {
            pred_decrease += dx[i] * (lins[k].g_x.0[i] + lambda * dx_diag_all[k][i] * dx[i]);
        }
        delta_x_all.push(dx_vec);
    }
    for j in 0..m {
        pred_decrease += delta_m_scaled[j] * (g_m_total[j] + lambda * d_m[j] * delta_m_scaled[j]);
    }

    Ok((delta_m_scaled, delta_x_all, pred_decrease))
}

// ---------------------------------------------------------------------------
// Step 4: Multi-Chain Parallel Profiled Adaptive MCMC (RAM)
// ---------------------------------------------------------------------------

struct AsteroidMapContext {
    x_map: CartesianElements,
    a_inv: Mat6,
    /// Columns of `A_k^{-1} B_k` (length `M`, in scaled mass coordinates).
    a_inv_b: Vec<Vec6>,
    jac_x: Vec<[[f64; 6]; 2]>,
}

struct ProfiledPosteriorContext<'a> {
    prepared: &'a [PreparedDataset],
    map_contexts: &'a [AsteroidMapContext],
    m_map_scaled: &'a [f64],
    mass_scales: &'a [f64],
    priors: &'a [Option<MassPrior>],
    force_config: &'a ForceConfig,
    ephem: &'a dyn PlanetaryEphemeris,
    table: &'a PerturberEphemerisTable,
}

impl ProfiledPosteriorContext<'_> {
    /// Evaluate the exact nonlinear N-body profiled log-posterior at scaled masses `m_scaled`
    /// with 1-step Schur orbit re-centering around each asteroid's MAP.
    fn log_posterior(&self, m_scaled: &[f64]) -> f64 {
        let m = m_scaled.len();
        let mut masses_solar = Vec::with_capacity(m);
        for j in 0..m {
            let mj = m_scaled[j] * self.mass_scales[j];
            if !mj.is_finite() || mj <= 0.0 {
                return f64::NEG_INFINITY;
            }
            masses_solar.push(mj);
        }

        let mut total_prof_chi2 = prior_chi2(&masses_solar, self.priors);
        let dm_scaled: Vec<f64> = (0..m).map(|j| m_scaled[j] - self.m_map_scaled[j]).collect();

        for (prepared, ctx) in self.prepared.iter().zip(self.map_contexts.iter()) {
            // Linear Schur prediction of conditional MAP state x_k^*(m)
            let mut shift = [0.0; 6];
            for (j, &dm_j) in dm_scaled.iter().enumerate() {
                for i in 0..6 {
                    shift[i] -= ctx.a_inv_b[j].0[i] * dm_j;
                }
            }
            let x_recentered = add_state_delta(&ctx.x_map, Vec6(shift));

            let force = match JointPerturberForceModel::new(
                self.ephem,
                self.force_config.clone(),
                prepared.frame,
                self.table,
                &masses_solar,
            ) {
                Ok(f) => f,
                Err(_) => return f64::NEG_INFINITY,
            };
            let prop = GaussRadau15::new(&force)
                .with_epsilon(ARC_IAS15_EPSILON)
                .with_initial_dt(5.0);
            let preds = match predict_arc_sky(&x_recentered, prepared, &force, &prop) {
                Ok(p) => p,
                Err(_) => return f64::NEG_INFINITY,
            };

            let mut chi2_k = 0.0;
            let mut grad_x = [0.0; 6];
            for (i, obs) in prepared.iter_ordered().enumerate() {
                let (ra, dec) = preds[i];
                let resid = sky_residual(obs, ra, dec);
                let w = &obs.weight;
                chi2_k += quad2(w, &resid);

                let wr0 = w[0][0] * resid[0] + w[0][1] * resid[1];
                let wr1 = w[1][0] * resid[0] + w[1][1] * resid[1];
                let hx = &ctx.jac_x[i];
                for col in 0..6 {
                    grad_x[col] += hx[0][col] * wr0 + hx[1][col] * wr1;
                }
            }

            // 1-step quadratic orbit re-centering correction:
            // chi2_prof = chi2(x^(0), m) - grad_x^T A_k^{-1} grad_x >= 0
            let g_vec = Vec6(grad_x);
            let dx_corr = ctx.a_inv.mul_vec(g_vec);
            let correction = g_vec.dot(dx_corr).max(0.0);
            let prof_chi2_k = (chi2_k - correction).max(0.0);
            if !prof_chi2_k.is_finite() {
                return f64::NEG_INFINITY;
            }
            total_prof_chi2 += prof_chi2_k;
        }

        -0.5 * total_prof_chi2
    }
}

struct ChainOutput {
    samples_solar: Vec<Vec<f64>>,
    post_burnin_accepted: usize,
    post_burnin_total: usize,
}

fn run_ram_chain(
    chain_id: usize,
    ctx: &ProfiledPosteriorContext<'_>,
    base_chol_scaled: &MatN,
    n_burnin: usize,
    n_samples: usize,
    seed: u64,
) -> Result<ChainOutput> {
    let m = ctx.m_map_scaled.len();
    let mut rng =
        ChaCha8Rng::seed_from_u64(splitmix64(seed ^ ((chain_id as u64 + 1) * 0x517C_C1B7)));

    // Initialize chain state: chain 0 at MAP, chains >= 1 overdispersed around MAP.
    let mut cur_m = ctx.m_map_scaled.to_vec();
    if chain_id > 0 {
        for _ in 0..50 {
            let u: Vec<f64> = (0..m).map(|_| sample_standard_normal(&mut rng)).collect();
            let step = lower_mat_mul_vec(base_chol_scaled, &u);
            let cand: Vec<f64> = (0..m)
                .map(|j| ctx.m_map_scaled[j] + 0.5 * step[j])
                .collect();
            if cand.iter().all(|&v| v.is_finite() && v > 0.0) {
                let lp = ctx.log_posterior(&cand);
                if lp.is_finite() {
                    cur_m = cand;
                    break;
                }
            }
        }
    }

    let mut cur_lp = ctx.log_posterior(&cur_m);
    if !cur_lp.is_finite() {
        return Err(StatOrbError::ConvergenceFailure(
            "initial MCMC state has non-finite log-posterior".into(),
        ));
    }

    // Optimal Gaussian random-walk scale: 2.38 / sqrt(M)
    let init_scale = 2.38 / (m as f64).sqrt().max(1.0);
    let mut prop_chol = MatN::zeros(m);
    for i in 0..m {
        for j in 0..=i {
            prop_chol.set(i, j, base_chol_scaled.get(i, j) * init_scale);
        }
    }

    let total_steps = n_burnin + n_samples;
    let mut samples_solar = Vec::with_capacity(n_samples);
    let mut post_burnin_accepted = 0usize;
    let mut post_burnin_total = 0usize;

    for step in 1..=total_steps {
        let u: Vec<f64> = (0..m).map(|_| sample_standard_normal(&mut rng)).collect();
        let proposal_step = lower_mat_mul_vec(&prop_chol, &u);
        let cand: Vec<f64> = (0..m).map(|j| cur_m[j] + proposal_step[j]).collect();

        let (alpha, cand_lp) = if cand.iter().all(|&v| v.is_finite() && v > 0.0) {
            let lp = ctx.log_posterior(&cand);
            if lp.is_finite() {
                ((lp - cur_lp).min(0.0).exp(), lp)
            } else {
                (0.0, f64::NEG_INFINITY)
            }
        } else {
            (0.0, f64::NEG_INFINITY)
        };

        let accept = alpha > 0.0 && rng.random::<f64>() < alpha;
        if accept {
            cur_m = cand;
            cur_lp = cand_lp;
        }

        // Adapt Cholesky factor during burn-in via Vihola (2012) Robust Adaptive
        // Metropolis (RAM) rank-1 update/downdate, then freeze for stationary sampling.
        if step <= n_burnin {
            let u_norm = u.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if u_norm > 1e-12 {
                let eta = (step as f64).powf(-RAM_GAMMA).min(1.0);
                let diff = alpha - RAM_TARGET_ACCEPTANCE;
                let mag = (eta * diff.abs()).min(0.5);
                if mag > 1e-15 {
                    let coeff = mag.sqrt() / u_norm;
                    let v: Vec<f64> = proposal_step.iter().map(|&x| x * coeff).collect();
                    let sign = if diff >= 0.0 { 1.0 } else { -1.0 };
                    let _ = cholesky_rank1_update(&mut prop_chol, &v, sign);
                }
            }
        }

        if step > n_burnin {
            post_burnin_total += 1;
            if accept {
                post_burnin_accepted += 1;
            }
            let unscaled: Vec<f64> = (0..m).map(|j| cur_m[j] * ctx.mass_scales[j]).collect();
            samples_solar.push(unscaled);
        }
    }

    Ok(ChainOutput {
        samples_solar,
        post_burnin_accepted,
        post_burnin_total,
    })
}

/// Gelman-Rubin split-`R_hat` (Vehtari et al. 2021) for a single parameter across chains.
/// Each chain is split into two equal halves, doubling the effective chain count to detect
/// both non-mixing across chains and non-stationarity within chains.
fn compute_split_r_hat(chains: &[ChainOutput], param_idx: usize) -> f64 {
    let mut half_traces: Vec<&[f64]> = Vec::with_capacity(chains.len() * 2);
    let mut owned_traces: Vec<Vec<f64>> = Vec::with_capacity(chains.len());
    for c in chains {
        let trace: Vec<f64> = c.samples_solar.iter().map(|s| s[param_idx]).collect();
        owned_traces.push(trace);
    }

    let min_len = owned_traces.iter().map(Vec::len).min().unwrap_or(0);
    let half_n = min_len / 2;
    if half_n < 2 {
        return 1.0;
    }

    for trace in &owned_traces {
        half_traces.push(&trace[..half_n]);
        half_traces.push(&trace[(min_len - half_n)..min_len]);
    }

    let m = half_traces.len();
    if m < 2 {
        return 1.0;
    }

    let n = half_n as f64;
    let mut means = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);
    for slice in &half_traces {
        let mu = slice.iter().sum::<f64>() / n;
        let var = slice.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0);
        means.push(mu);
        vars.push(var);
    }

    let grand_mean = means.iter().sum::<f64>() / m as f64;
    let b = (n / (m - 1) as f64)
        * means
            .iter()
            .map(|&mu| (mu - grand_mean).powi(2))
            .sum::<f64>();
    let w = vars.iter().sum::<f64>() / m as f64;

    if w <= 1e-30 {
        return if b <= 1e-30 { 1.0 } else { f64::INFINITY };
    }
    let var_hat = ((n - 1.0) / n) * w + b / n;
    (var_hat / w).max(1.0).sqrt()
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

/// Jointly estimate the masses of `M` massive perturbing asteroids across `K` independent
/// test asteroids using Block-Arrow Schur-Complement Levenberg-Marquardt followed by
/// optional multi-chain parallel profiled Adaptive MCMC (RAM).
pub fn estimate_joint_asteroid_masses(
    perturbers: &[PerturberSpec],
    datasets: &[TestAsteroidDataset],
    ephem: &dyn PlanetaryEphemeris,
    config: &JointMassConfig,
) -> Result<JointMassResult> {
    if perturbers.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "estimate_joint_asteroid_masses requires at least one perturber".into(),
        ));
    }
    if datasets.is_empty() {
        return Err(StatOrbError::InsufficientData(
            "estimate_joint_asteroid_masses requires at least one test asteroid dataset".into(),
        ));
    }
    if config.run_mcmc && (config.n_chains == 0 || config.n_samples_per_chain == 0) {
        return Err(StatOrbError::InvalidArgument(
            "when run_mcmc is true, n_chains and n_samples_per_chain must be >= 1".into(),
        ));
    }

    // Validate perturbers & extract priors.
    let m = perturbers.len();
    let mut priors: Vec<Option<MassPrior>> = Vec::with_capacity(m);
    let mut masses_solar: Vec<f64> = Vec::with_capacity(m);
    let mut mass_scales: Vec<f64> = Vec::with_capacity(m);
    let mut perturber_names: Vec<String> = Vec::with_capacity(m);

    for p in perturbers {
        if !p.initial_mass_solar.is_finite() || p.initial_mass_solar <= 0.0 {
            return Err(StatOrbError::InvalidArgument(format!(
                "perturber '{}' initial_mass_solar must be positive and finite",
                p.name
            )));
        }
        let prior = match (p.prior_mass_mean, p.prior_mass_sigma) {
            (Some(mean), Some(sigma)) => {
                if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
                    return Err(StatOrbError::InvalidArgument(format!(
                        "perturber '{}' has invalid Gaussian mass prior",
                        p.name
                    )));
                }
                Some(MassPrior {
                    mean_solar: mean,
                    sigma_solar: sigma,
                })
            }
            (None, None) => None,
            _ => {
                return Err(StatOrbError::InvalidArgument(format!(
                    "perturber '{}' must specify both prior_mass_mean and prior_mass_sigma, or neither",
                    p.name
                )));
            }
        };
        priors.push(prior);
        masses_solar.push(p.initial_mass_solar);
        mass_scales.push(p.initial_mass_solar.max(1e-12));
        perturber_names.push(p.name.clone());
    }

    // Prepare and validate test-asteroid datasets.
    let prepared: Vec<PreparedDataset> = datasets
        .iter()
        .map(|ds| PreparedDataset::from_dataset(ds, config.solar_light_deflection))
        .collect::<Result<Vec<_>>>()?;

    // Determine global time span covering all perturber epochs, dataset epochs, and observations.
    let mut t_min_mjd = f64::INFINITY;
    let mut t_max_mjd = f64::NEG_INFINITY;
    let mut t_min_epoch = datasets[0].epoch;
    let mut t_max_epoch = datasets[0].epoch;

    let mut consider_epoch = |ep: Epoch| {
        let mjd = ep.mjd_tt();
        if mjd < t_min_mjd {
            t_min_mjd = mjd;
            t_min_epoch = ep;
        }
        if mjd > t_max_mjd {
            t_max_mjd = mjd;
            t_max_epoch = ep;
        }
    };

    for p in perturbers {
        consider_epoch(p.epoch);
    }
    for (ds, prep) in datasets.iter().zip(prepared.iter()) {
        consider_epoch(ds.epoch);
        for obs in prep.iter_ordered() {
            consider_epoch(obs.epoch);
        }
    }

    // Step 1: Build perturber ephemeris table and fast Hermite planetary cache once.
    let table_frame = datasets[0].initial_state.frame;
    let cached_ephem = CachedPlanetaryEphemeris::build(
        ephem,
        &config.force_config.perturbers,
        t_min_epoch,
        t_max_epoch,
        PLANET_CACHE_STEP_DAYS,
        table_frame,
    )?;
    let ephem: &dyn PlanetaryEphemeris = &cached_ephem;
    let table = PerturberEphemerisTable::build(
        perturbers,
        t_min_epoch,
        t_max_epoch,
        DEFAULT_EPHEM_STEP_DAYS,
        table_frame,
        &config.force_config,
        ephem,
    )?;

    // Step 3: Block-Arrow Schur-Complement Joint Levenberg-Marquardt.
    // Pre-align each test asteroid's 6D orbit in parallel at the initial masses so large
    // initial orbital errors do not swamp the perturber mass signal on iteration 0.
    let mut states: Vec<CartesianElements> = if config.max_lm_iterations > 0 {
        datasets
            .par_iter()
            .zip(prepared.par_iter())
            .map(|(ds, prep)| {
                prealign_asteroid_orbit(
                    &ds.initial_state,
                    prep,
                    &masses_solar,
                    &config.force_config,
                    ephem,
                    &table,
                )
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        datasets.iter().map(|d| d.initial_state).collect()
    };
    let mut lambda = 1e-3_f64;
    let mut nielsen_nu = 2.0_f64;

    let init_per_chi2: Vec<f64> = states
        .par_iter()
        .zip(prepared.par_iter())
        .map(|(st, prep)| {
            evaluate_asteroid_chi2(st, prep, &masses_solar, &config.force_config, ephem, &table)
        })
        .collect::<Result<Vec<_>>>()?;
    let mut cur_obj = init_per_chi2.iter().sum::<f64>() + prior_chi2(&masses_solar, &priors);

    for _iter in 0..config.max_lm_iterations {
        let lins: Vec<AsteroidLinearization> = states
            .par_iter()
            .zip(prepared.par_iter())
            .map(|(st, prep)| {
                linearize_asteroid(
                    st,
                    prep,
                    &masses_solar,
                    &mass_scales,
                    &config.force_config,
                    ephem,
                    &table,
                    false,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let mut accepted = false;
        let mut last_rel_obj_change = f64::INFINITY;
        let mut last_max_rel_mass_step = f64::INFINITY;
        let mut last_max_state_step = f64::INFINITY;

        for _sub in 0..25 {
            let step_res = solve_schur_lm_step(&lins, &masses_solar, &mass_scales, &priors, lambda);
            let Ok((delta_m_scaled, delta_x_all, pred_decrease)) = step_res else {
                lambda *= nielsen_nu;
                nielsen_nu *= 2.0;
                if lambda > 1e16 {
                    break;
                }
                continue;
            };

            // Enforce strictly positive physical masses m_j > 0 and prevent single-step collapse.
            let mut trial_masses = Vec::with_capacity(m);
            let mut valid_masses = true;
            for j in 0..m {
                let mj = masses_solar[j] + mass_scales[j] * delta_m_scaled[j];
                let min_step_mass = (0.1 * masses_solar[j]).max(1e-16 * mass_scales[j]);
                if !mj.is_finite() || mj < min_step_mass {
                    valid_masses = false;
                    break;
                }
                trial_masses.push(mj);
            }
            if !valid_masses {
                lambda *= nielsen_nu;
                nielsen_nu *= 2.0;
                if lambda > 1e16 {
                    break;
                }
                continue;
            }

            let trial_states: Vec<CartesianElements> = states
                .iter()
                .zip(delta_x_all.iter())
                .map(|(st, &dx)| add_state_delta(st, dx))
                .collect();

            let trial_per_chi2_res: Result<Vec<f64>> = trial_states
                .par_iter()
                .zip(prepared.par_iter())
                .map(|(st, prep)| {
                    evaluate_asteroid_chi2(
                        st,
                        prep,
                        &trial_masses,
                        &config.force_config,
                        ephem,
                        &table,
                    )
                })
                .collect();

            let Ok(trial_per_chi2) = trial_per_chi2_res else {
                lambda *= nielsen_nu;
                nielsen_nu *= 2.0;
                if lambda > 1e16 {
                    break;
                }
                continue;
            };

            let trial_obj = trial_per_chi2.iter().sum::<f64>() + prior_chi2(&trial_masses, &priors);
            let actual_decrease = cur_obj - trial_obj;
            let rho = if pred_decrease > 0.0 && trial_obj.is_finite() {
                actual_decrease / pred_decrease
            } else {
                -1.0
            };

            if rho > 0.0 && trial_obj.is_finite() {
                last_rel_obj_change = actual_decrease.abs() / cur_obj.max(1.0);
                last_max_rel_mass_step = (0..m)
                    .map(|j| {
                        (trial_masses[j] - masses_solar[j]).abs()
                            / masses_solar[j].max(mass_scales[j])
                    })
                    .fold(0.0_f64, f64::max);
                last_max_state_step = delta_x_all
                    .iter()
                    .map(|dx| dx.norm())
                    .fold(0.0_f64, f64::max);

                states = trial_states;
                masses_solar = trial_masses;
                cur_obj = trial_obj;

                let factor = (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
                lambda = (lambda * factor).max(1e-12);
                nielsen_nu = 2.0;
                accepted = true;
                break;
            } else {
                lambda *= nielsen_nu;
                nielsen_nu *= 2.0;
                if lambda > 1e16 {
                    break;
                }
            }
        }

        if !accepted {
            break;
        }
        if last_rel_obj_change < 1e-11
            && last_max_rel_mass_step < 1e-8
            && last_max_state_step < 1e-10
        {
            break;
        }
    }

    // Final undamped linearization at converged MAP for exact Schur-complement covariance
    // and profiled MCMC tangent-space context.
    let final_lins: Vec<AsteroidLinearization> = states
        .par_iter()
        .zip(prepared.par_iter())
        .map(|(st, prep)| {
            linearize_asteroid(
                st,
                prep,
                &masses_solar,
                &mass_scales,
                &config.force_config,
                ephem,
                &table,
                config.run_mcmc,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let per_asteroid_chi2: Vec<f64> = final_lins.iter().map(|l| l.chi2).collect();
    let total_chi2: f64 = per_asteroid_chi2.iter().sum();
    let total_obs_components: usize = prepared.iter().map(|p| 2 * p.active_count()).sum();
    let n_params = 6 * datasets.len() + m;
    let dof = total_obs_components.saturating_sub(n_params);
    let reduced_chi2 = if dof > 0 {
        total_chi2 / dof as f64
    } else {
        total_chi2
    };

    // Assemble undamped (lambda = 0) Schur complement S_0 in scaled mass coordinates.
    let mut schur_scaled = MatN::zeros(m);
    let mut map_contexts: Vec<AsteroidMapContext> = Vec::with_capacity(datasets.len());

    for (k, lin) in final_lins.into_iter().enumerate() {
        let a_inv = invert_6x6_equilibrated(&lin.a_mat)?;
        let mut a_inv_b = Vec::with_capacity(m);
        for &b_col in &lin.b_cols {
            a_inv_b.push(a_inv.mul_vec(b_col));
        }
        for r in 0..m {
            for (c, &ab_c) in a_inv_b.iter().enumerate() {
                let val = schur_scaled.get(r, c) + lin.c_mat.get(r, c) - lin.b_cols[r].dot(ab_c);
                schur_scaled.set(r, c, val);
            }
        }
        if config.run_mcmc {
            map_contexts.push(AsteroidMapContext {
                x_map: states[k],
                a_inv,
                a_inv_b,
                jac_x: lin.jac_x,
            });
        }
    }

    for j in 0..m {
        if let Some(p) = priors[j] {
            let sigma_scaled = p.sigma_solar / mass_scales[j];
            let inv_var = 1.0 / (sigma_scaled * sigma_scaled);
            schur_scaled.set(j, j, schur_scaled.get(j, j) + inv_var);
        }
    }
    for i in 0..m {
        for j in (i + 1)..m {
            let v = 0.5 * (schur_scaled.get(i, j) + schur_scaled.get(j, i));
            schur_scaled.set(i, j, v);
            schur_scaled.set(j, i, v);
        }
    }

    let cov_scaled = match invert_nxn_equilibrated(&schur_scaled) {
        Ok(c) => c,
        Err(_) => {
            // Minimal Tikhonov safeguard if a perturber has zero close-encounter sensitivity
            // and no Gaussian prior.
            let mut reg = schur_scaled.clone();
            for i in 0..m {
                let d = reg.get(i, i).abs().max(1.0);
                reg.set(i, i, reg.get(i, i) + 1e-12 * d);
            }
            invert_nxn_equilibrated(&reg)?
        }
    };

    let mut mass_covariance = vec![vec![0.0; m]; m];
    let mut map_mass_sigmas_solar = vec![0.0; m];
    for i in 0..m {
        for j in 0..m {
            mass_covariance[i][j] = cov_scaled.get(i, j) * mass_scales[i] * mass_scales[j];
        }
        map_mass_sigmas_solar[i] = mass_covariance[i][i].max(0.0).sqrt();
    }

    // Step 4: Optional Multi-Chain Parallel Profiled Adaptive MCMC (RAM).
    let (mcmc_mass_samples, mcmc_mass_means, mcmc_mass_stds, r_hat, acceptance_rate) =
        if config.run_mcmc {
            let m_map_scaled: Vec<f64> = (0..m).map(|j| masses_solar[j] / mass_scales[j]).collect();
            let base_chol_scaled = cholesky_with_jitter(&cov_scaled)?;

            let posterior_ctx = ProfiledPosteriorContext {
                prepared: &prepared,
                map_contexts: &map_contexts,
                m_map_scaled: &m_map_scaled,
                mass_scales: &mass_scales,
                priors: &priors,
                force_config: &config.force_config,
                ephem,
                table: &table,
            };

            let chain_outputs: Vec<ChainOutput> = (0..config.n_chains)
                .into_par_iter()
                .map(|cid| {
                    run_ram_chain(
                        cid,
                        &posterior_ctx,
                        &base_chol_scaled,
                        config.n_burnin,
                        config.n_samples_per_chain,
                        config.seed,
                    )
                })
                .collect::<Result<Vec<_>>>()?;

            let r_hat_vec: Vec<f64> = (0..m)
                .map(|j| compute_split_r_hat(&chain_outputs, j))
                .collect();

            let total_acc: usize = chain_outputs.iter().map(|c| c.post_burnin_accepted).sum();
            let total_prop: usize = chain_outputs.iter().map(|c| c.post_burnin_total).sum();
            let acc_rate = if total_prop > 0 {
                total_acc as f64 / total_prop as f64
            } else {
                0.0
            };

            let total_samples: usize = chain_outputs.iter().map(|c| c.samples_solar.len()).sum();
            let mut pooled = Vec::with_capacity(total_samples);
            for chain in chain_outputs {
                pooled.extend(chain.samples_solar);
            }

            let mut means = vec![0.0; m];
            let mut stds = vec![0.0; m];
            if !pooled.is_empty() {
                let n_f = pooled.len() as f64;
                for sample in &pooled {
                    for j in 0..m {
                        means[j] += sample[j];
                    }
                }
                for mean in &mut means {
                    *mean /= n_f;
                }
                if pooled.len() > 1 {
                    for sample in &pooled {
                        for j in 0..m {
                            let d = sample[j] - means[j];
                            stds[j] += d * d;
                        }
                    }
                    let denom = (pooled.len() - 1) as f64;
                    for s in &mut stds {
                        *s = (*s / denom).sqrt();
                    }
                }
            }

            (pooled, means, stds, r_hat_vec, acc_rate)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), 0.0)
        };

    Ok(JointMassResult {
        perturber_names,
        map_masses_solar: masses_solar,
        map_mass_sigmas_solar,
        mass_covariance,
        test_asteroid_states: states,
        per_asteroid_chi2,
        total_chi2,
        reduced_chi2,
        mcmc_mass_samples,
        mcmc_mass_means,
        mcmc_mass_stds,
        r_hat,
        acceptance_rate,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use statorb_core::constants::{RAD_TO_ARCSEC, SUN_RADIUS_AU};
    use statorb_ephem::SUN_SCHWARZSCHILD_AU;

    fn ang_rad(a: Vec3, b: Vec3) -> f64 {
        a.cross(b).norm().atan2(a.dot(b))
    }

    fn unit(ra: f64, dec: f64) -> Vec3 {
        let (sa, ca) = ra.sin_cos();
        let (sd, cd) = dec.sin_cos();
        Vec3::new(cd * ca, cd * sa, sd)
    }

    /// Deflection (rad) applied by `observed_radec` and the deflected unit vector.
    fn deflect(target: Vec3, observer: Vec3) -> (f64, Vec3, Vec3) {
        let rho = target - observer;
        let (ra0, de0) = observed_radec(rho, target, observer, false);
        let (ra1, de1) = observed_radec(rho, target, observer, true);
        let (p0, p1) = (unit(ra0, de0), unit(ra1, de1));
        (ang_rad(p0, p1), p0, p1)
    }

    #[test]
    fn solar_light_deflection_limb_quadrature_sign_and_klioner_formula() {
        let e_au = 1.0;
        let observer = Vec3::new(e_au, 0.0, 0.0);
        let sun_dir = -observer.normalized().unwrap();

        // Star grazing the solar limb (impact parameter R_sun) seen from 1 AU.
        let theta = (SUN_RADIUS_AU / e_au).asin();
        let p_limb = Vec3::new(-theta.cos(), theta.sin(), 0.0);
        let (d_limb, p0, p1) = deflect(observer + p_limb * 1e12, observer);
        let limb_arcsec = d_limb * RAD_TO_ARCSEC;
        // Exact infinite-source Klioner value 2GM/(c^2 E) * cot(theta/2) and the classic
        // Einstein limit 4GM/(c^2 R_sun).
        let exact = SUN_SCHWARZSCHILD_AU / e_au / (0.5 * theta).tan() * RAD_TO_ARCSEC;
        let einstein = 2.0 * SUN_SCHWARZSCHILD_AU / SUN_RADIUS_AU * RAD_TO_ARCSEC;
        eprintln!(
            "limb deflection {limb_arcsec:.6}\" (Klioner exact {exact:.6}\", 4GM/c^2R {einstein:.6}\")"
        );
        assert!(
            (limb_arcsec - exact).abs() < 1e-6,
            "{limb_arcsec} vs {exact}"
        );
        assert!((limb_arcsec - 1.7505).abs() < 1e-3, "{limb_arcsec}");
        // Light bends toward the Sun => apparent direction moves away from it.
        assert!(ang_rad(sun_dir, p1) > ang_rad(sun_dir, p0));

        // Same vector as the closed form du = 2GM/c^2 ((u x e) x u) / (|r_obs| (1 + u.e)).
        let e_hat = observer.normalized().unwrap();
        let du = p_limb.cross(e_hat).cross(p_limb) * (SUN_SCHWARZSCHILD_AU / e_au)
            / (1.0 + p_limb.dot(e_hat));
        let p_formula = (p_limb + du).normalized().unwrap();
        assert!(ang_rad(p_formula, p1) < 1e-12, "{}", ang_rad(p_formula, p1));

        // Distant source at 90 deg elongation: 2GM/(c^2 E) = 4.072 mas.
        let (d_quad, q0, q1) = deflect(observer + Vec3::new(0.0, 1e12, 0.0), observer);
        let quad_mas = d_quad * RAD_TO_ARCSEC * 1e3;
        assert!((quad_mas - SUN_SCHWARZSCHILD_AU * RAD_TO_ARCSEC * 1e3).abs() < 1e-6);
        assert!((quad_mas - 4.07).abs() < 0.01, "{quad_mas}");
        assert!(ang_rad(sun_dir, q1) > ang_rad(sun_dir, q0));

        // Main-belt asteroid (r = 2.5 AU) at 90 deg elongation: finite-distance Klioner term
        // |e x q| / (1 + q.e) = 0.9165 / 1.4 => ~2.67 mas.
        let y = (2.5_f64 * 2.5 - 1.0).sqrt();
        let (d_mb, _, _) = deflect(Vec3::new(1.0, y, 0.0), observer);
        let mb_mas = d_mb * RAD_TO_ARCSEC * 1e3;
        let q = Vec3::new(1.0, y, 0.0) / 2.5;
        let want = SUN_SCHWARZSCHILD_AU * e_hat.cross(q).norm() / (1.0 + q.dot(e_hat))
            * RAD_TO_ARCSEC
            * 1e3;
        eprintln!("quadrature deflection: distant {quad_mas:.4} mas, main-belt {mb_mas:.4} mas");
        assert!((mb_mas - want).abs() < 1e-6, "{mb_mas} vs {want}");
        assert!(mb_mas > 2.0 && mb_mas < 3.5, "{mb_mas}");
    }
}
