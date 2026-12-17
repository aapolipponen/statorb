//! Planetary ephemerides (JPL SPK/BSP Type 2/3 DAF reader + analytical VSOP/Standish fallback),
//! MPC observatory catalog & Earth rotation, spacecraft/Gaia observer positions,
//! and iterative light-time / aberration / relativistic topocentric ephemeris computation.

#![forbid(unsafe_code)]

use serde::{Deserialize, Serialize};
use statorb_core::{Epoch, Frame, Mat6, Result, Vec3, Vec6};

pub mod analytical;
pub mod eop;
pub mod ephemeris;
pub mod observatory;
pub mod spk;

pub use analytical::{AnalyticalEphemeris, StandishTable};
pub use eop::{EopRecord, EopTable};
pub use ephemeris::{
    apply_aberration, apply_solar_deflection, compute_ephemeris, compute_ephemeris_barycentric,
    compute_ephemeris_iterative, compute_ephemeris_iterative_batch, project_covariance_to_sky,
    sky_plane_jacobian, SUN_SCHWARZSCHILD_AU,
};
pub use observatory::{
    observatory_geocentric_state, observatory_geocentric_state_dut1,
    observatory_geocentric_state_eop, observer_heliocentric_state, observer_heliocentric_state_eop,
    polar_motion_matrix, ObservatoryCatalog,
};
pub use spk::SpkEphemeris;

/// Major Solar System bodies for ephemerides & N-body perturbations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Body {
    Sun = 10,
    Mercury = 1,
    Venus = 2,
    EarthMoonBarycenter = 3,
    Mars = 4,
    Jupiter = 5,
    Saturn = 6,
    Uranus = 7,
    Neptune = 8,
    Pluto = 9,
    Earth = 399,
    Moon = 301,
}

impl Body {
    pub const ALL_PERTURBERS: [Body; 10] = [
        Body::Mercury,
        Body::Venus,
        Body::Earth,
        Body::Moon,
        Body::Mars,
        Body::Jupiter,
        Body::Saturn,
        Body::Uranus,
        Body::Neptune,
        Body::Pluto,
    ];

    pub fn gm_au3_day2(self) -> f64 {
        use statorb_core::constants::*;
        match self {
            Body::Sun => GM_SUN,
            Body::Mercury => GM_MERCURY,
            Body::Venus => GM_VENUS,
            Body::EarthMoonBarycenter => GM_EMB,
            Body::Earth => GM_EARTH,
            Body::Moon => GM_MOON,
            Body::Mars => GM_MARS,
            Body::Jupiter => GM_JUPITER,
            Body::Saturn => GM_SATURN,
            Body::Uranus => GM_URANUS,
            Body::Neptune => GM_NEPTUNE,
            Body::Pluto => GM_PLUTO,
        }
    }
}

/// Trait for planetary ephemeris providers (JPL SPK/BSP binary files or built-in analytical model).
/// Returns heliocentric state [x, y, z, vx, vy, vz] in AU and AU/day in the requested J2000 Frame.
pub trait PlanetaryEphemeris: Send + Sync {
    /// Heliocentric position and velocity of `body` at `epoch` in `frame`.
    fn body_state_heliocentric(&self, body: Body, epoch: Epoch, frame: Frame) -> Result<Vec6>;

    /// Barycentric position and velocity of the Sun at `epoch` in `frame`.
    fn sun_state_barycentric(&self, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        let _ = (epoch, frame);
        Ok(Vec6::ZERO)
    }
}

/// MPC Observatory record (parallax constants rho*cos(phi'), rho*sin(phi') in Earth radii, longitude east in rad).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Observatory {
    pub code: String,
    pub lon_east_rad: f64,
    pub rho_cos_phi: f64,
    pub rho_sin_phi: f64,
    pub name: String,
}

/// Topocentric ephemeris result for a single orbit at a single epoch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EphemerisPoint {
    pub epoch: Epoch,
    pub ra_rad: f64,
    pub dec_rad: f64,
    /// On-sky RA rate d(RA)/dt * cos(Dec) in rad/day (not the plain d(RA)/dt).
    pub dra_dt_rad_day: f64,
    pub ddec_dt_rad_day: f64,
    pub delta_au: f64,   // observer-target distance
    pub r_helio_au: f64, // Sun-target distance
    pub phase_angle_rad: f64,
    pub solar_elongation_rad: f64,
    pub v_mag: f64,
    pub light_time_days: f64,
}

/// Sky-plane 2x2 uncertainty ellipse and full partials d(RA*cosDec, Dec)/d(state).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EphemerisCovariance {
    pub point: EphemerisPoint,
    pub sigma_ra_cos_dec_rad: f64,
    pub sigma_dec_rad: f64,
    pub corr_ra_dec: f64,
    pub semi_major_rad: f64,
    pub semi_minor_rad: f64,
    pub pos_angle_rad: f64,
    pub jacobian_sky_wrt_cart: [[f64; 6]; 2],
    pub propagated_cov: Mat6,
}

/// Observer heliocentric state at an epoch (either from MPC observatory code or explicit spacecraft vector).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ObserverState {
    pub epoch: Epoch,
    pub pos_helio: Vec3,
    pub vel_helio: Vec3,
    pub frame: Frame,
    /// Sun's barycentric velocity (AU/day) at `epoch` in `frame` for solar-reflex light-time correction.
    #[serde(default)]
    pub sun_bary_vel: Vec3,
}

impl ObserverState {
    /// Construct an observer state with zero solar barycentric reflex velocity.
    pub fn new(epoch: Epoch, pos_helio: Vec3, vel_helio: Vec3, frame: Frame) -> Self {
        Self {
            epoch,
            pos_helio,
            vel_helio,
            frame,
            sun_bary_vel: Vec3::ZERO,
        }
    }
}
