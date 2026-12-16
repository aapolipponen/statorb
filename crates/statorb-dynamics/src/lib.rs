//! Dynamical force models and numerical/analytical orbit propagators with variational equations (6x6 STM).
//!
//! * [`forces`]: heliocentric N-body force model (direct + indirect terms), 1PN Schwarzschild
//!   relativity, Marsden et al. (1973) cometary non-gravitational acceleration, with exact
//!   analytical partials `da/dr`, `da/dv`.
//! * [`twobody`]: universal-variable two-body propagator with exact 6x6 STM.
//! * [`ias15`]: 15th-order Gauss-Radau integrator (Everhart 1985; Rein & Spiegel 2015)
//!   with compensated summation, adaptive steps, variational equations and close-approach
//!   detection.
//! * [`bulirsch_stoer`]: Gragg-Bulirsch-Stoer extrapolation integrator.
//! * [`batch`]: rayon-parallel batch propagation.

#![forbid(unsafe_code)]
// Index loops mirror the component-wise formulas of the numerical methods.
#![allow(clippy::needless_range_loop)]
// `!(x > 0.0)` deliberately rejects NaN as well as non-positive values.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

pub mod batch;
pub mod bulirsch_stoer;
pub mod forces;
pub mod ias15;
pub mod twobody;

#[cfg(test)]
pub(crate) mod test_util;

pub use batch::{propagate_batch, propagate_batch_with_stm};
pub use bulirsch_stoer::BulirschStoer;
pub use forces::{
    de440_asteroids_from_spk, AsteroidMassSpec, MassivePerturber, NBodyForceModel,
    SpkAsteroidPerturber, TwoBodyForceModel, JPL_DE440_ASTEROIDS_16,
};
pub use ias15::GaussRadau15;
pub use twobody::{stumpff, UniversalTwoBody};

use serde::{Deserialize, Serialize};
use statorb_core::{CartesianElements, Epoch, Mat6, Result, Vec3};
use statorb_ephem::{Body, PlanetaryEphemeris};

/// Configuration for N-body & non-gravitational force models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForceConfig {
    pub perturbers: Vec<Body>,
    pub relativity: bool,
    pub non_grav_a1: f64,
    pub non_grav_a2: f64,
    pub non_grav_a3: f64,
}

impl Default for ForceConfig {
    fn default() -> Self {
        Self {
            perturbers: Body::ALL_PERTURBERS.to_vec(),
            relativity: true,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
        }
    }
}

/// Pluggable force model trait computing heliocentric acceleration and 3x3 gravity gradient d(a)/d(r).
pub trait ForceModel: Send + Sync {
    fn acceleration(&self, epoch: Epoch, pos: Vec3, vel: Vec3) -> Result<Vec3>;

    /// Acceleration and partial derivatives da/dr (3x3) and da/dv (3x3) for variational equations.
    #[allow(clippy::type_complexity)]
    fn acceleration_and_partials(
        &self,
        epoch: Epoch,
        pos: Vec3,
        vel: Vec3,
    ) -> Result<(Vec3, [[f64; 3]; 3], [[f64; 3]; 3])>;
}

/// Close approach record detected during integration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CloseApproach {
    pub body: Body,
    pub epoch: Epoch,
    pub distance_au: f64,
    pub rel_vel_au_day: f64,
}

/// Pluggable orbit propagator trait supporting state and optional 6x6 State Transition Matrix (STM).
pub trait Propagator: Send + Sync {
    fn propagate_state(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<CartesianElements>;

    fn propagate_with_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<(CartesianElements, Mat6)>;
}

/// Marker struct holding reference to ephemeris for N-body propagation.
pub struct DynamicsPlaceholder<'a>(pub &'a dyn PlanetaryEphemeris);
