//! Planetary radar astrometry (round-trip time delay and Doppler frequency shift)
//! with barycentric solar-reflex geometry and 1PN general-relativistic Shapiro delay.
//!
//! Conventions follow JPL Horizons / MPC radar astrometry:
//! * `obs.epoch` is the signal **reception** time `t_rx` at the receiving antenna (`rx_code`).
//! * Round-trip delay is reported in **microseconds**: `(tau_up + tau_down) * 86400 * 1e6`.
//! * Doppler frequency shift is reported in **Hz**: `f_doppler = f_rx - f_tx = -f_tx * d(tau_up + tau_down)/dt_rx`
//!   (positive for an approaching target, negative for a receding target).
//! * Both monostatic (`tx_code == rx_code`, e.g. Goldstone DSS-14 `253`) and bistatic
//!   (`tx_code != rx_code`, e.g. Goldstone `253` -> Green Bank `256`) configurations are supported.

use serde::{Deserialize, Serialize};
use statorb_core::constants::{C_AU_DAY, DAY_SEC, DEG_TO_RAD, GM_SUN, INV_C_DAY_AU};
use statorb_core::{CartesianElements, Epoch, Frame, Result, StatOrbError, Vec3};
use statorb_dynamics::Propagator;
use statorb_ephem::observatory::is_space_based;
use statorb_ephem::{
    observatory_geocentric_state_eop, Body, EopTable, Observatory, ObservatoryCatalog,
    PlanetaryEphemeris,
};

/// 1PN solar Shapiro delay coefficient `2 * GM_SUN / c^3` in days (PPN `gamma = 1`).
pub const SHAPIRO_COEFF_DAYS: f64 = 2.0 * GM_SUN / (C_AU_DAY * C_AU_DAY * C_AU_DAY);

/// Maximum light-time iterations per radar leg.
const MAX_LT_ITER: usize = 15;
/// Convergence tolerance for radar leg light-time iteration (days; ~0.086 ns).
const LT_TOL_DAYS: f64 = 1e-15;

/// Built-in major planetary radar stations:
/// `(mpc_code, lon_east_deg, rho_cos_phi, rho_sin_phi, name)`.
///
/// Parallax constants for `251`, `252`, `253`, `254`, `255`, `256`, `257`, `265`, `500`
/// are exact IAU MPC values; `258` (DSS-24) and `259` (DSS-26) use WGS84 geocentric parallax
/// constants.
pub const BUILTIN_RADAR_OBSERVATORIES: &[(&str, f64, f64, f64, &str)] = &[
    ("251", 293.246_92, 0.949_577, 0.312_734, "Arecibo"),
    (
        "252",
        243.205_12,
        0.817_719,
        0.573_979,
        "Goldstone DSS-13, Fort Irwin",
    ),
    (
        "253",
        243.110_47,
        0.815_913,
        0.576_510,
        "Goldstone DSS-14, Fort Irwin",
    ),
    (
        "254",
        288.511_28,
        0.736_973,
        0.673_692,
        "Haystack, Westford",
    ),
    (
        "255",
        33.186_89,
        0.705_965,
        0.705_886,
        "Evpatoria (Yevpatoriya)",
    ),
    ("256", 280.160_17, 0.784_451, 0.618_320, "Green Bank"),
    (
        "257",
        243.124_61,
        0.816_796,
        0.575_252,
        "Goldstone DSS-25, Fort Irwin",
    ),
    (
        "258",
        243.125_16,
        0.816_792,
        0.575_257,
        "Goldstone DSS-24, Fort Irwin",
    ),
    (
        "259",
        243.127_46,
        0.816_833,
        0.575_201,
        "Goldstone DSS-26, Fort Irwin",
    ),
    ("265", 148.981_27, 0.816_109, -0.576_148, "Canberra DSS-43"),
    ("500", 0.0, 0.0, 0.0, "Geocentric"),
];

/// Look up a station in the built-in planetary radar observatory table.
pub fn builtin_radar_observatory(code: &str) -> Option<Observatory> {
    BUILTIN_RADAR_OBSERVATORIES
        .iter()
        .find(|&&(c, _, _, _, _)| c == code)
        .map(|&(c, lon_deg, rho_cos, rho_sin, name)| Observatory {
            code: c.to_string(),
            lon_east_rad: lon_deg * DEG_TO_RAD,
            rho_cos_phi: rho_cos,
            rho_sin_phi: rho_sin,
            name: name.to_string(),
        })
}

/// Build an [`ObservatoryCatalog`] populated with all built-in planetary radar stations.
pub fn builtin_radar_catalog() -> ObservatoryCatalog {
    let mut cat = ObservatoryCatalog::new();
    for &(c, lon_deg, rho_cos, rho_sin, name) in BUILTIN_RADAR_OBSERVATORIES {
        cat.insert(Observatory {
            code: c.to_string(),
            lon_east_rad: lon_deg * DEG_TO_RAD,
            rho_cos_phi: rho_cos,
            rho_sin_phi: rho_sin,
            name: name.to_string(),
        });
    }
    cat
}

/// Resolve a radar observatory code: checks `catalog` first (if present and ground-based),
/// then falls back to [`builtin_radar_observatory`].
pub fn resolve_radar_observatory(code: &str, catalog: &ObservatoryCatalog) -> Result<Observatory> {
    if let Ok(obs) = catalog.get(code) {
        if !is_space_based(obs) {
            return Ok(obs.clone());
        }
    }
    if let Some(obs) = builtin_radar_observatory(code) {
        return Ok(obs);
    }
    Err(StatOrbError::UnknownObservatory(code.to_string()))
}

/// Type of planetary radar measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RadarMeasurementKind {
    /// Round-trip time delay in microseconds.
    DelayMicrosec,
    /// Doppler frequency shift `f_rx - f_tx` in Hz.
    DopplerHz,
}

/// A single planetary radar delay or Doppler observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadarObservation {
    pub designation: String,
    /// Reception epoch at the receiving antenna.
    pub epoch: Epoch,
    pub kind: RadarMeasurementKind,
    /// Observed value: microseconds for [`RadarMeasurementKind::DelayMicrosec`],
    /// Hz for [`RadarMeasurementKind::DopplerHz`].
    pub value: f64,
    /// 1-sigma measurement uncertainty in the same units as `value`.
    pub sigma: f64,
    /// Transmitter frequency in MHz (e.g. `2380.0` for Arecibo S-band, `8560.0` for Goldstone X-band).
    pub freq_mhz: f64,
    /// MPC code of the transmitting antenna (e.g. `"253"`).
    pub tx_code: String,
    /// MPC code of the receiving antenna (e.g. `"253"` or `"256"`).
    pub rx_code: String,
    pub active: bool,
}

/// Predicted radar observables and round-trip bounce geometry.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RadarPrediction {
    /// Predicted observable matching `obs.kind` (microseconds or Hz).
    pub value: f64,
    /// Total round-trip delay `(tau_up + tau_down)` in microseconds.
    pub delay_us: f64,
    /// Doppler shift `f_rx - f_tx` in Hz.
    pub doppler_hz: f64,
    /// Uplink light-time (transmitter -> target bounce) in days, including Shapiro delay.
    pub tau_up_days: f64,
    /// Downlink light-time (target bounce -> receiver) in days, including Shapiro delay.
    pub tau_down_days: f64,
    /// Combined uplink + downlink 1PN solar Shapiro delay in microseconds.
    pub shapiro_us: f64,
    /// Bounce epoch `t_rx - tau_down` at the target.
    pub bounce_epoch: Epoch,
    /// Transmission epoch `t_bounce - tau_up` at the transmitter.
    pub tx_epoch: Epoch,
}

/// 1PN solar Shapiro delay in days for a photon leg with endpoint heliocentric distances
/// `r1_helio`, `r2_helio` and barycentric separation `rho` (all in AU).
#[inline]
pub fn shapiro_delay_days(r1_helio: f64, r2_helio: f64, rho: f64) -> f64 {
    let num = (r1_helio + r2_helio + rho).max(1e-12);
    let den = (r1_helio + r2_helio - rho).max(1e-12);
    SHAPIRO_COEFF_DAYS * (num / den).ln()
}

/// Exact time derivative `d(shapiro_delay_days)/dt` for a leg.
#[inline]
fn shapiro_rate(
    r1_helio: f64,
    r2_helio: f64,
    rho: f64,
    r1_dot: f64,
    r2_dot: f64,
    rho_dot: f64,
) -> f64 {
    let sum = r1_helio + r2_helio;
    let num = (sum + rho).max(1e-12);
    let den = (sum - rho).max(1e-12);
    let r_sum_dot = r1_dot + r2_dot;
    SHAPIRO_COEFF_DAYS * ((r_sum_dot + rho_dot) / num - (r_sum_dot - rho_dot) / den)
}

/// Exact spatial gradient `d(shapiro_delay_days)/d(r_target)` (days/AU) holding station fixed.
#[inline]
fn shapiro_grad_target(
    r_station_helio: f64,
    r_target_helio: Vec3,
    u_station_to_target: Vec3,
    rho: f64,
) -> Vec3 {
    let r_t = r_target_helio.norm();
    if r_t <= 1e-12 {
        return Vec3::ZERO;
    }
    let r_t_hat = r_target_helio / r_t;
    let sum = r_station_helio + r_t;
    let num = (sum + rho).max(1e-12);
    let den = (sum - rho).max(1e-12);
    SHAPIRO_COEFF_DAYS
        * ((r_t_hat + u_station_to_target) / num - (r_t_hat - u_station_to_target) / den)
}

#[derive(Clone, Copy)]
struct StationState {
    pos_bary: Vec3,
    vel_bary: Vec3,
    pos_helio: Vec3,
    vel_helio: Vec3,
    earth_vel_bary: Vec3,
    earth_accel_bary: Vec3,
    topo_pos: Vec3,
    topo_vel: Vec3,
}

/// Topocentric relativistic proper-time offset `(TDB - TT)_topo = (v_earth_bary . r_topo) / c^2`
/// in days (Moyer 2003, JPL Monograph 2, Eq. 2-26).
#[inline]
fn tdb_minus_tt_topo_days(s: &StationState) -> f64 {
    s.earth_vel_bary.dot(s.topo_pos) * (INV_C_DAY_AU * INV_C_DAY_AU)
}

/// Time derivative `d(TDB - TT)_topo / dt = (v_earth_bary . v_topo + a_earth_bary . r_topo) / c^2`
/// (dimensionless; Moyer 2003 Eq. 13-53). Captures the ~1.8 Hz X-band proper-time frequency
/// difference between intercontinental bistatic stations (e.g. Goldstone -> Evpatoria).
#[inline]
fn tdb_minus_tt_topo_rate(s: &StationState) -> f64 {
    (s.earth_vel_bary.dot(s.topo_vel) + s.earth_accel_bary.dot(s.topo_pos))
        * (INV_C_DAY_AU * INV_C_DAY_AU)
}

fn station_state_eq<E: PlanetaryEphemeris + ?Sized>(
    obs: &Observatory,
    epoch: Epoch,
    ephem: &E,
    eop: Option<&EopTable>,
) -> Result<StationState> {
    let earth = ephem.body_state_heliocentric(Body::Earth, epoch, Frame::Equatorial)?;
    let topo = observatory_geocentric_state_eop(obs, epoch, Frame::Equatorial, eop)?;
    // Refine topocentric velocity via 4-point Richardson derivative of station position
    // so Earth precession/nutation, polar motion, and GAST equation-of-equinoxes rates are exact.
    let topo_vel = if obs.rho_cos_phi == 0.0 && obs.rho_sin_phi == 0.0 {
        Vec3::ZERO
    } else {
        let h = 2.0_f64.powi(-10);
        let p1 =
            observatory_geocentric_state_eop(obs, epoch.add_days(h), Frame::Equatorial, eop)?.pos();
        let m1 = observatory_geocentric_state_eop(obs, epoch.add_days(-h), Frame::Equatorial, eop)?
            .pos();
        let p2 =
            observatory_geocentric_state_eop(obs, epoch.add_days(2.0 * h), Frame::Equatorial, eop)?
                .pos();
        let m2 = observatory_geocentric_state_eop(
            obs,
            epoch.add_days(-2.0 * h),
            Frame::Equatorial,
            eop,
        )?
        .pos();
        ((p1 - m1) * 8.0 - (p2 - m2)) / (12.0 * h)
    };
    let sun = ephem.sun_state_barycentric(epoch, Frame::Equatorial)?;
    let earth_pos_helio = earth.pos();
    let re2 = earth_pos_helio.norm_sq();
    let earth_accel_bary = if re2 > 1e-12 {
        earth_pos_helio * (-GM_SUN / (re2 * re2.sqrt()))
    } else {
        Vec3::ZERO
    };
    let earth_vel_bary = sun.vel() + earth.vel();
    let pos_helio = earth_pos_helio + topo.pos();
    let vel_helio = earth.vel() + topo_vel;
    Ok(StationState {
        pos_bary: sun.pos() + pos_helio,
        vel_bary: sun.vel() + vel_helio,
        pos_helio,
        vel_helio,
        earth_vel_bary,
        earth_accel_bary,
        topo_pos: topo.pos(),
        topo_vel,
    })
}

/// Internal converged bounce geometry used for both prediction and bounce-epoch partials.
pub(crate) struct RadarGeometry {
    pub prediction: RadarPrediction,
    rx: StationState,
    tx: StationState,
    tx_accel_bary: Vec3,
    sun_b_pos: Vec3,
    sun_b_vel: Vec3,
    r_t_helio: Vec3,
    v_t_helio: Vec3,
    v_t_bary: Vec3,
    rho_down: f64,
    rho_up: f64,
    u_down: Vec3,
    u_up: Vec3,
}

/// Evaluate exact `d(tau_total)/dt_rx` from the bounce-epoch target and station states.
#[allow(clippy::too_many_arguments)]
fn eval_dtau_dt_rx(
    r_t_helio: Vec3,
    v_t_helio: Vec3,
    r_t_bary: Vec3,
    v_t_bary: Vec3,
    rx: StationState,
    tx: StationState,
) -> Result<f64> {
    let rho_down_vec = r_t_bary - rx.pos_bary;
    let rho_down = rho_down_vec.norm();
    let rho_up_vec = r_t_bary - tx.pos_bary;
    let rho_up = rho_up_vec.norm();
    if !rho_down.is_finite() || rho_down <= 1e-12 || !rho_up.is_finite() || rho_up <= 1e-12 {
        return Err(StatOrbError::Singular(
            "degenerate zero radar range in Doppler calculation".into(),
        ));
    }
    let u_down = rho_down_vec / rho_down;
    let u_up = rho_up_vec / rho_up;

    let a1 = u_down.dot(v_t_bary) * INV_C_DAY_AU;
    let a2 = u_down.dot(rx.vel_bary) * INV_C_DAY_AU;
    let b1 = u_up.dot(v_t_bary) * INV_C_DAY_AU;
    let b2 = u_up.dot(tx.vel_bary) * INV_C_DAY_AU;

    // Geometric rates first (used to evaluate the tiny O(1e-12) Shapiro rate terms).
    let dtau_down_geom = (a1 - a2) / (1.0 + a1);
    let tb_dot_geom = 1.0 - dtau_down_geom;
    let dtau_up_geom = (b1 - b2) * tb_dot_geom / (1.0 - b2);
    let ttx_dot_geom = tb_dot_geom - dtau_up_geom;

    let r_rx_h = rx.pos_helio.norm();
    let r_tx_h = tx.pos_helio.norm();
    let r_t_h = r_t_helio.norm();
    let r_rx_h_dot = if r_rx_h > 1e-12 {
        rx.pos_helio.dot(rx.vel_helio) / r_rx_h
    } else {
        0.0
    };
    let r_tx_h_dot = if r_tx_h > 1e-12 {
        (tx.pos_helio.dot(tx.vel_helio) / r_tx_h) * ttx_dot_geom
    } else {
        0.0
    };
    let r_t_h_dot = if r_t_h > 1e-12 {
        (r_t_helio.dot(v_t_helio) / r_t_h) * tb_dot_geom
    } else {
        0.0
    };

    let rho_down_dot = u_down.dot(v_t_bary * tb_dot_geom - rx.vel_bary);
    let s_down_dot = shapiro_rate(r_rx_h, r_t_h, rho_down, r_rx_h_dot, r_t_h_dot, rho_down_dot);

    let rho_up_dot = u_up.dot(v_t_bary * tb_dot_geom - tx.vel_bary * ttx_dot_geom);
    let s_up_dot = shapiro_rate(r_tx_h, r_t_h, rho_up, r_tx_h_dot, r_t_h_dot, rho_up_dot);

    let dtau_down = (a1 - a2 + s_down_dot) / (1.0 + a1);
    let tb_dot = 1.0 - dtau_down;
    let dtau_up = ((b1 - b2) * tb_dot + s_up_dot) / (1.0 - b2);
    let dtau_coord = dtau_down + dtau_up;
    // Transform coordinate-time rate d(tau_TDB)/dt_rx into proper-time rate d(tau_TT)/dt_rx
    // (Moyer 2003 Eq. 13-53). Exact time derivative of the proper delay
    // tau_proper = tau_coord - (TDB - TT)_topo(rx) + (TDB - TT)_topo(tx).
    let dtau_proper =
        dtau_coord - tdb_minus_tt_topo_rate(&rx) + tdb_minus_tt_topo_rate(&tx) * (1.0 - dtau_coord);
    Ok(dtau_proper)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_radar_geometry<P, E>(
    state0: &CartesianElements,
    epoch0: Epoch,
    obs: &RadarObservation,
    prop: &P,
    ephem: &E,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
    need_tx_accel: bool,
) -> Result<RadarGeometry>
where
    P: Propagator + ?Sized,
    E: PlanetaryEphemeris + ?Sized,
{
    if !obs.freq_mhz.is_finite() || obs.freq_mhz < 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "radar transmitter frequency must be finite and non-negative".into(),
        ));
    }
    if obs.kind == RadarMeasurementKind::DopplerHz && obs.freq_mhz <= 0.0 {
        return Err(StatOrbError::InvalidArgument(
            "radar Doppler observation requires positive transmitter frequency".into(),
        ));
    }

    let tx_obs = resolve_radar_observatory(&obs.tx_code, catalog)?;
    let rx_obs = resolve_radar_observatory(&obs.rx_code, catalog)?;
    let t_rx = obs.epoch;
    let rx = station_state_eq(&rx_obs, t_rx, ephem, eop)?;
    let r_rx_h = rx.pos_helio.norm();

    // 1. Downlink leg iteration: t_bounce = t_rx - tau_down.
    let mut tau_down = 0.0;
    let mut r_t_helio = Vec3::ZERO;
    let mut v_t_helio = Vec3::ZERO;
    let mut sun_b_pos = Vec3::ZERO;
    let mut sun_b_vel = Vec3::ZERO;
    let mut r_t_bary = Vec3::ZERO;
    let mut v_t_bary = Vec3::ZERO;
    let mut rho_down = 0.0;
    let mut u_down = Vec3::ZERO;
    let mut shapiro_down = 0.0;
    let mut converged_down = false;

    for _ in 0..MAX_LT_ITER {
        let t_bounce = t_rx.add_days(-tau_down);
        let dt_sub = t_rx.sub_days(t_bounce) - tau_down;
        let st = prop.propagate_state(state0, epoch0, t_bounce)?;
        let r_h_raw = Frame::rotate_vec3(st.pos, st.frame, Frame::Equatorial);
        v_t_helio = Frame::rotate_vec3(st.vel, st.frame, Frame::Equatorial);
        let sun_b = ephem.sun_state_barycentric(t_bounce, Frame::Equatorial)?;
        sun_b_pos = sun_b.pos();
        sun_b_vel = sun_b.vel();
        // Sub-ULP time compensation eliminates MJD f64 quantization jitter (~7e-12 d).
        r_t_helio = r_h_raw + v_t_helio * dt_sub;
        v_t_bary = sun_b_vel + v_t_helio;
        r_t_bary = sun_b_pos + sun_b_vel * dt_sub + r_t_helio;

        let rho_vec = r_t_bary - rx.pos_bary;
        rho_down = rho_vec.norm();
        if !rho_down.is_finite() || rho_down <= 1e-12 {
            return Err(StatOrbError::Singular(
                "degenerate zero downlink range in radar prediction".into(),
            ));
        }
        u_down = rho_vec / rho_down;
        shapiro_down = shapiro_delay_days(r_rx_h, r_t_helio.norm(), rho_down);
        let tau_new = rho_down * INV_C_DAY_AU + shapiro_down;
        let diff = (tau_new - tau_down).abs();
        tau_down = tau_new;
        if diff < LT_TOL_DAYS {
            converged_down = true;
            break;
        }
    }
    if !converged_down {
        return Err(StatOrbError::ConvergenceFailure(
            "radar downlink light-time iteration did not converge".into(),
        ));
    }
    let t_bounce = t_rx.add_days(-tau_down);

    // 2. Uplink leg iteration: t_tx = t_bounce - tau_up.
    let r_t_h = r_t_helio.norm();
    let mut tau_up = tau_down;
    let mut tx = station_state_eq(&tx_obs, t_bounce.add_days(-tau_up), ephem, eop)?;
    let mut rho_up = 0.0;
    let mut u_up = Vec3::ZERO;
    let mut shapiro_up = 0.0;
    let mut converged_up = false;

    for _ in 0..MAX_LT_ITER {
        let t_tx = t_rx.add_days(-(tau_down + tau_up));
        let dt_sub = t_rx.sub_days(t_tx) - (tau_down + tau_up);
        let tx_raw = station_state_eq(&tx_obs, t_tx, ephem, eop)?;
        tx = StationState {
            pos_bary: tx_raw.pos_bary + tx_raw.vel_bary * dt_sub,
            vel_bary: tx_raw.vel_bary,
            pos_helio: tx_raw.pos_helio + tx_raw.vel_helio * dt_sub,
            vel_helio: tx_raw.vel_helio,
            earth_vel_bary: tx_raw.earth_vel_bary,
            earth_accel_bary: tx_raw.earth_accel_bary,
            topo_pos: tx_raw.topo_pos + tx_raw.topo_vel * dt_sub,
            topo_vel: tx_raw.topo_vel,
        };
        let rho_vec = r_t_bary - tx.pos_bary;
        rho_up = rho_vec.norm();
        if !rho_up.is_finite() || rho_up <= 1e-12 {
            return Err(StatOrbError::Singular(
                "degenerate zero uplink range in radar prediction".into(),
            ));
        }
        u_up = rho_vec / rho_up;
        shapiro_up = shapiro_delay_days(tx.pos_helio.norm(), r_t_h, rho_up);
        let tau_new = rho_up * INV_C_DAY_AU + shapiro_up;
        let diff = (tau_new - tau_up).abs();
        tau_up = tau_new;
        if diff < LT_TOL_DAYS {
            converged_up = true;
            break;
        }
    }
    if !converged_up {
        return Err(StatOrbError::ConvergenceFailure(
            "radar uplink light-time iteration did not converge".into(),
        ));
    }
    let t_tx = t_bounce.add_days(-tau_up);

    let dtau_dt_rx = eval_dtau_dt_rx(r_t_helio, v_t_helio, r_t_bary, v_t_bary, rx, tx)?;
    let tau_proper_days =
        (tau_up + tau_down) - tdb_minus_tt_topo_days(&rx) + tdb_minus_tt_topo_days(&tx);
    let delay_us = tau_proper_days * DAY_SEC * 1e6;
    let doppler_hz = -(obs.freq_mhz * 1e6) * dtau_dt_rx;
    let shapiro_us = (shapiro_up + shapiro_down) * DAY_SEC * 1e6;
    let value = match obs.kind {
        RadarMeasurementKind::DelayMicrosec => delay_us,
        RadarMeasurementKind::DopplerHz => doppler_hz,
    };

    let tx_accel_bary = if need_tx_accel {
        let dt_a = 1e-4;
        let tx_p = station_state_eq(&tx_obs, t_tx.add_days(dt_a), ephem, eop)?;
        let tx_m = station_state_eq(&tx_obs, t_tx.add_days(-dt_a), ephem, eop)?;
        (tx_p.vel_bary - tx_m.vel_bary) / (2.0 * dt_a)
    } else {
        Vec3::ZERO
    };

    Ok(RadarGeometry {
        prediction: RadarPrediction {
            value,
            delay_us,
            doppler_hz,
            tau_up_days: tau_up,
            tau_down_days: tau_down,
            shapiro_us,
            bounce_epoch: t_bounce,
            tx_epoch: t_tx,
        },
        rx,
        tx,
        tx_accel_bary,
        sun_b_pos,
        sun_b_vel,
        r_t_helio,
        v_t_helio,
        v_t_bary,
        rho_down,
        rho_up,
        u_down,
        u_up,
    })
}

impl RadarGeometry {
    /// Exact partial derivative `d(tau_down)/d(r_t_helio)` and `d(tau_total)/d(r_t_helio)`
    /// (in days/AU, Equatorial frame) at fixed bounce epoch `t_bounce`.
    fn delay_partials_days_eq(&self) -> (Vec3, Vec3) {
        let q_down = self.u_down * INV_C_DAY_AU
            + shapiro_grad_target(
                self.rx.pos_helio.norm(),
                self.r_t_helio,
                self.u_down,
                self.rho_down,
            );
        let q_up = self.u_up * INV_C_DAY_AU
            + shapiro_grad_target(
                self.tx.pos_helio.norm(),
                self.r_t_helio,
                self.u_up,
                self.rho_up,
            );
        let dtau_down_dr = q_down / (1.0 + q_down.dot(self.v_t_bary));
        let b2 = self.u_up.dot(self.tx.vel_bary) * INV_C_DAY_AU;
        let dtau_total_dr = ((1.0 - q_up.dot(self.v_t_bary)) * dtau_down_dr + q_up) / (1.0 - b2);
        (dtau_down_dr, dtau_total_dr)
    }

    /// Exact 1x6 partial derivative `d(obs_value) / d(r_t(t_bounce), v_t(t_bounce))`
    /// expressed in `state_frame`, given the target's heliocentric acceleration `accel_t_eq`
    /// at `t_bounce` (Equatorial frame, AU/day^2).
    pub(crate) fn bounce_state_partials(
        &self,
        obs: &RadarObservation,
        state_frame: Frame,
        accel_t_eq: Vec3,
    ) -> Result<[f64; 6]> {
        let (dtau_down_dr, dtau_total_dr) = self.delay_partials_days_eq();
        let g_eq = match obs.kind {
            RadarMeasurementKind::DelayMicrosec => {
                // Exact partial of tau_proper = tau_coord - (TDB-TT)_topo(rx) + (TDB-TT)_topo(tx),
                // since d(t_tx)/d(r_t) = -dtau_total_dr at fixed reception epoch t_rx.
                let proper_scale = 1.0 - tdb_minus_tt_topo_rate(&self.tx);
                let g_r = dtau_total_dr * (proper_scale * DAY_SEC * 1e6);
                [g_r.x(), g_r.y(), g_r.z(), 0.0, 0.0, 0.0]
            }
            RadarMeasurementKind::DopplerHz => {
                // Local bounce-state evaluation with exact linear shift of t_bounce and t_tx
                // (zero extra propagations or ephemeris calls).
                let eval_dop = |dr: Vec3, dv: Vec3| -> Result<f64> {
                    let dt_b = -dtau_down_dr.dot(dr);
                    let dt_tx = -dtau_total_dr.dot(dr);
                    let r_h = self.r_t_helio + dr + self.v_t_helio * dt_b;
                    let v_h = self.v_t_helio + dv + accel_t_eq * dt_b;
                    let r_b = self.sun_b_pos + self.sun_b_vel * dt_b + r_h;
                    let v_b = self.sun_b_vel + v_h;
                    let topo_accel = self.tx_accel_bary - self.tx.earth_accel_bary;
                    let tx_shifted = StationState {
                        pos_bary: self.tx.pos_bary + self.tx.vel_bary * dt_tx,
                        vel_bary: self.tx.vel_bary + self.tx_accel_bary * dt_tx,
                        pos_helio: self.tx.pos_helio + self.tx.vel_helio * dt_tx,
                        vel_helio: self.tx.vel_helio + self.tx_accel_bary * dt_tx,
                        earth_vel_bary: self.tx.earth_vel_bary + self.tx.earth_accel_bary * dt_tx,
                        earth_accel_bary: self.tx.earth_accel_bary,
                        topo_pos: self.tx.topo_pos + self.tx.topo_vel * dt_tx,
                        topo_vel: self.tx.topo_vel + topo_accel * dt_tx,
                    };
                    let dtau_dt = eval_dtau_dt_rx(r_h, v_h, r_b, v_b, self.rx, tx_shifted)?;
                    Ok(-(obs.freq_mhz * 1e6) * dtau_dt)
                };
                let mut g = [0.0; 6];
                let hr = 1e-7;
                let hv = 1e-9;
                for i in 0..3 {
                    let mut dr = Vec3::ZERO;
                    dr.0[i] = hr;
                    g[i] = (eval_dop(dr, Vec3::ZERO)? - eval_dop(-dr, Vec3::ZERO)?) / (2.0 * hr);

                    let mut dv = Vec3::ZERO;
                    dv.0[i] = hv;
                    g[3 + i] =
                        (eval_dop(Vec3::ZERO, dv)? - eval_dop(Vec3::ZERO, -dv)?) / (2.0 * hv);
                }
                g
            }
        };

        // Rotate gradient from Equatorial back to state_frame:
        // g_eq . (R * dx_frame) = (R^T * g_eq) . dx_frame.
        let gr_eq = Vec3::new(g_eq[0], g_eq[1], g_eq[2]);
        let gv_eq = Vec3::new(g_eq[3], g_eq[4], g_eq[5]);
        let gr = Frame::rotate_vec3(gr_eq, Frame::Equatorial, state_frame);
        let gv = Frame::rotate_vec3(gv_eq, Frame::Equatorial, state_frame);
        Ok([gr.x(), gr.y(), gr.z(), gv.x(), gv.y(), gv.z()])
    }
}

/// Predict a planetary radar observation (round-trip delay in microseconds and Doppler shift
/// in Hz) with barycentric solar-reflex bounce geometry, 1PN solar Shapiro delay on both
/// uplink and downlink legs, and topocentric relativistic proper-time clock correction
/// (Moyer 2003).
pub fn predict_radar_observation<P, E>(
    state0: &CartesianElements,
    epoch0: Epoch,
    obs: &RadarObservation,
    prop: &P,
    ephem: &E,
    catalog: &ObservatoryCatalog,
) -> Result<RadarPrediction>
where
    P: Propagator + ?Sized,
    E: PlanetaryEphemeris + ?Sized,
{
    predict_radar_observation_eop(state0, epoch0, obs, prop, ephem, catalog, None)
}

/// [`predict_radar_observation`] with optional IERS Earth Orientation Parameters (`DUT1` and
/// polar motion) applied to both transmitting and receiving radar stations.
pub fn predict_radar_observation_eop<P, E>(
    state0: &CartesianElements,
    epoch0: Epoch,
    obs: &RadarObservation,
    prop: &P,
    ephem: &E,
    catalog: &ObservatoryCatalog,
    eop: Option<&EopTable>,
) -> Result<RadarPrediction>
where
    P: Propagator + ?Sized,
    E: PlanetaryEphemeris + ?Sized,
{
    Ok(solve_radar_geometry(state0, epoch0, obs, prop, ephem, catalog, eop, false)?.prediction)
}

#[cfg(test)]
mod tests {
    use super::*;
    use statorb_core::constants::{AU_KM, C_KM_S, DEG_TO_RAD};
    use statorb_core::TimeScale;
    use statorb_dynamics::{ForceConfig, GaussRadau15, NBodyForceModel, TwoBodyForceModel};
    use statorb_ephem::AnalyticalEphemeris;

    fn neo_at_0p1_au(ephem: &AnalyticalEphemeris, epoch: Epoch) -> CartesianElements {
        let earth = ephem
            .body_state_heliocentric(Body::Earth, epoch, Frame::Equatorial)
            .unwrap();
        // Place NEO 0.1 AU radially outward from Earth with a clear relative velocity.
        let r_hat = earth.pos().normalized().unwrap();
        let pos = earth.pos() + r_hat * 0.1 + Vec3::new(0.0, 0.0, 0.005);
        let vel = earth.vel() + r_hat * 0.005 + Vec3::new(0.002, -0.003, 0.001);
        CartesianElements::new(pos, vel, Frame::Equatorial)
    }

    #[test]
    fn builtin_radar_table_resolves_major_stations() {
        let empty_cat = ObservatoryCatalog::new();
        for code in [
            "251", "252", "253", "254", "255", "256", "257", "258", "259",
        ] {
            let obs = resolve_radar_observatory(code, &empty_cat).unwrap();
            assert_eq!(obs.code, code);
            assert!(obs.lon_east_rad.is_finite());
            assert!(obs.rho_cos_phi > 0.5 && obs.rho_cos_phi < 1.0);
        }
        // Fallback to arbitrary optical/MPC catalog code works.
        let opt_cat = ObservatoryCatalog::builtin();
        let f51 = resolve_radar_observatory("F51", &opt_cat).unwrap();
        assert_eq!(f51.code, "F51");
        assert!(resolve_radar_observatory("ZZZ", &opt_cat).is_err());
    }

    #[test]
    fn radar_delay_doppler_neo_0p1_au_and_fd_consistency() {
        let ephem = AnalyticalEphemeris::new();
        let cat = ObservatoryCatalog::builtin();
        let epoch = Epoch::from_mjd(60_500.0, TimeScale::Tt);
        let state = neo_at_0p1_au(&ephem, epoch);
        let force = TwoBodyForceModel { mu: GM_SUN };
        let prop = GaussRadau15::new(&force);

        let freq_mhz = 2380.0; // Arecibo S-band (AnalyticalEphemeris Moon velocity omits d(precession)/dt ~0.036 mm/s)
        let obs_delay = RadarObservation {
            designation: "NEO-TEST".into(),
            epoch,
            kind: RadarMeasurementKind::DelayMicrosec,
            value: 0.0,
            sigma: 1.0,
            freq_mhz,
            tx_code: "253".into(),
            rx_code: "253".into(),
            active: true,
        };
        let pred =
            predict_radar_observation(&state, epoch, &obs_delay, &prop, &ephem, &cat).unwrap();

        // Round-trip delay at ~0.1 AU should be ~2 * 0.1 AU / c ~ 99.8 s ~ 1e8 us.
        let expected_us = 2.0 * 0.1 * AU_KM / C_KM_S * 1e6;
        assert!(
            (pred.delay_us - expected_us).abs() < 0.05 * expected_us,
            "delay {} us vs expected ~{} us",
            pred.delay_us,
            expected_us
        );
        // Shapiro delay is positive and of order ~1-20 us.
        assert!(
            pred.shapiro_us > 0.1 && pred.shapiro_us < 100.0,
            "shapiro {} us",
            pred.shapiro_us
        );
        // Doppler should be on the order of tens/hundreds of kHz (receding -> negative).
        assert!(
            pred.doppler_hz < -1e4 && pred.doppler_hz > -1e7,
            "doppler {} Hz",
            pred.doppler_hz
        );

        // Verify exact consistency between centered finite difference d(delay)/dt_rx and -Doppler / f_tx.
        let dt = 2.0_f64.powi(-11);
        let delay_at = |obs: &RadarObservation, offset: f64| -> f64 {
            let mut o = obs.clone();
            o.epoch = epoch.add_days(offset);
            let p = predict_radar_observation(&state, epoch, &o, &prop, &ephem, &cat).unwrap();
            p.delay_us / (DAY_SEC * 1e6)
        };
        let dtau_dt_fd = (8.0 * (delay_at(&obs_delay, dt) - delay_at(&obs_delay, -dt))
            - (delay_at(&obs_delay, 2.0 * dt) - delay_at(&obs_delay, -2.0 * dt)))
            / (12.0 * dt);
        let doppler_from_fd = -(freq_mhz * 1e6) * dtau_dt_fd;
        let diff_hz = (pred.doppler_hz - doppler_from_fd).abs();
        assert!(
            diff_hz < 1e-3,
            "Doppler analytical ({:.6} Hz) vs FD ({:.6} Hz): diff = {:.6e} Hz",
            pred.doppler_hz,
            doppler_from_fd,
            diff_hz
        );

        // Also test bistatic radar (Goldstone 253 -> Green Bank 256).
        let mut obs_bistatic = obs_delay.clone();
        obs_bistatic.rx_code = "256".into();
        obs_bistatic.kind = RadarMeasurementKind::DopplerHz;
        let pred_bi =
            predict_radar_observation(&state, epoch, &obs_bistatic, &prop, &ephem, &cat).unwrap();
        let dtau_bi_fd = (8.0 * (delay_at(&obs_bistatic, dt) - delay_at(&obs_bistatic, -dt))
            - (delay_at(&obs_bistatic, 2.0 * dt) - delay_at(&obs_bistatic, -2.0 * dt)))
            / (12.0 * dt);
        let dop_bi_fd = -(freq_mhz * 1e6) * dtau_bi_fd;
        assert!(
            (pred_bi.doppler_hz - dop_bi_fd).abs() < 1e-3,
            "bistatic Doppler analytical ({:.6}) vs FD ({:.6})",
            pred_bi.doppler_hz,
            dop_bi_fd
        );

        // Also verify X-band (8560 MHz) agreement to < 1e-4 Hz using a C^inf ephemeris whose
        // velocity is the exact time derivative of its position (no moon precession mismatch).
        struct SmoothEarthEphem;
        impl PlanetaryEphemeris for SmoothEarthEphem {
            fn body_state_heliocentric(
                &self,
                _body: Body,
                ep: Epoch,
                frame: Frame,
            ) -> Result<statorb_core::Vec6> {
                let n = GM_SUN.sqrt();
                let th = n * ep.sub_days(Epoch::J2000);
                let (s, c) = th.sin_cos();
                let r = Vec3::new(c, s, 0.0);
                let v = Vec3::new(-n * s, n * c, 0.0);
                Ok(statorb_core::Vec6::from_pos_vel(
                    Frame::rotate_vec3(r, Frame::Ecliptic, frame),
                    Frame::rotate_vec3(v, Frame::Ecliptic, frame),
                ))
            }
        }
        let smooth_ephem = SmoothEarthEphem;
        let earth0 = smooth_ephem
            .body_state_heliocentric(Body::Earth, epoch, Frame::Equatorial)
            .unwrap();
        let r_hat = earth0.pos().normalized().unwrap();
        let st_smooth = CartesianElements::new(
            earth0.pos() + r_hat * 0.1 + Vec3::new(0.0, 0.0, 0.005),
            earth0.vel() + r_hat * 0.005 + Vec3::new(0.002, -0.003, 0.001),
            Frame::Equatorial,
        );
        let obs_x = RadarObservation {
            freq_mhz: 8560.0,
            ..obs_delay
        };
        let px = predict_radar_observation(&st_smooth, epoch, &obs_x, &prop, &smooth_ephem, &cat)
            .unwrap();
        let delay_smooth = |off: f64| -> f64 {
            let mut o = obs_x.clone();
            o.epoch = epoch.add_days(off);
            let p = predict_radar_observation(&st_smooth, epoch, &o, &prop, &smooth_ephem, &cat)
                .unwrap();
            p.delay_us / (DAY_SEC * 1e6)
        };
        let dtau_x_fd = (8.0 * (delay_smooth(dt) - delay_smooth(-dt))
            - (delay_smooth(2.0 * dt) - delay_smooth(-2.0 * dt)))
            / (12.0 * dt);
        let dop_x_fd = -(8560.0 * 1e6) * dtau_x_fd;
        assert!(
            (px.doppler_hz - dop_x_fd).abs() < 1e-4,
            "X-band smooth Doppler ({:.6}) vs FD ({:.6}): diff = {:.6e} Hz",
            px.doppler_hz,
            dop_x_fd,
            (px.doppler_hz - dop_x_fd).abs()
        );
    }

    #[test]
    fn radar_bounce_partials_match_full_finite_differences() {
        let ephem = AnalyticalEphemeris::new();
        let cat = ObservatoryCatalog::builtin();
        let epoch0 = Epoch::from_mjd(60_480.0, TimeScale::Tt);
        let obs_epoch = epoch0.add_days(20.0);
        // Orbit in Ecliptic frame to exercise frame rotation in bounce_state_partials.
        let st_at_obs = neo_at_0p1_au(&ephem, obs_epoch);
        let st_ecl_obs = CartesianElements::new(
            Frame::rotate_vec3(st_at_obs.pos, Frame::Equatorial, Frame::Ecliptic),
            Frame::rotate_vec3(st_at_obs.vel, Frame::Equatorial, Frame::Ecliptic),
            Frame::Ecliptic,
        );
        let cfg = ForceConfig {
            perturbers: vec![Body::Earth, Body::Jupiter],
            relativity: true,
            ..ForceConfig::default()
        };
        let force = NBodyForceModel::new(&ephem, cfg, Frame::Ecliptic);
        let prop = GaussRadau15::new(&force);
        let state0 = prop
            .propagate_state(&st_ecl_obs, obs_epoch, epoch0)
            .unwrap();

        for kind in [
            RadarMeasurementKind::DelayMicrosec,
            RadarMeasurementKind::DopplerHz,
        ] {
            let obs = RadarObservation {
                designation: "NEO-FD".into(),
                epoch: obs_epoch,
                kind,
                value: 0.0,
                sigma: 1.0,
                freq_mhz: 2380.0,
                tx_code: "251".into(),
                rx_code: "253".into(),
                active: true,
            };
            let geom = solve_radar_geometry(&state0, epoch0, &obs, &prop, &ephem, &cat, None, true)
                .unwrap();
            let (st_b, phi) = prop
                .propagate_with_stm(&state0, epoch0, geom.prediction.bounce_epoch)
                .unwrap();
            let acc_frame = statorb_dynamics::ForceModel::acceleration(
                &force,
                geom.prediction.bounce_epoch,
                st_b.pos,
                st_b.vel,
            )
            .unwrap();
            let acc_eq = Frame::rotate_vec3(acc_frame, st_b.frame, Frame::Equatorial);
            let g_b = geom
                .bounce_state_partials(&obs, st_b.frame, acc_eq)
                .unwrap();
            let mut h_analytic = [0.0; 6];
            for j in 0..6 {
                h_analytic[j] = (0..6).map(|m| g_b[m] * phi.0[m][j]).sum();
            }

            let x0 = state0.to_vec6();
            for j in 0..6 {
                let step = if j < 3 { 1e-6 } else { 1e-8 };
                let mut xp = x0;
                let mut xm = x0;
                xp.0[j] += step;
                xm.0[j] -= step;
                let vp = predict_radar_observation(
                    &CartesianElements::from_vec6(xp, state0.frame),
                    epoch0,
                    &obs,
                    &prop,
                    &ephem,
                    &cat,
                )
                .unwrap()
                .value;
                let vm = predict_radar_observation(
                    &CartesianElements::from_vec6(xm, state0.frame),
                    epoch0,
                    &obs,
                    &prop,
                    &ephem,
                    &cat,
                )
                .unwrap()
                .value;
                let fd = (vp - vm) / (2.0 * step);
                let scale = h_analytic[j].abs().max(fd.abs()).max(1e-6);
                let rel = (h_analytic[j] - fd).abs() / scale;
                assert!(
                    rel < 1e-5,
                    "{kind:?} col {j}: analytic={:e} fd={:e} rel={rel:e}",
                    h_analytic[j],
                    fd
                );
            }
        }
        // Keep DEG_TO_RAD import used cleanly across tests if needed.
        let _ = DEG_TO_RAD;
    }

    #[test]
    fn bistatic_gr_clock_shift_and_eop_consistency() {
        // Intercontinental bistatic Goldstone (253) -> Evpatoria (255) at X-band (8510 MHz)
        // must include the Moyer (2003) relativistic proper-time clock shift (~1-2 Hz) and
        // maintain exact FD consistency d(delay_us)/dt_rx == -doppler_hz / f_tx.
        let ephem = AnalyticalEphemeris::new();
        let cat = builtin_radar_catalog();
        let epoch = Epoch::from_mjd(49_883.312_5, TimeScale::Utc); // 1995-06-15 07:30 UTC
        let state = neo_at_0p1_au(&ephem, epoch);
        let force = TwoBodyForceModel { mu: GM_SUN };
        let prop = GaussRadau15::new(&force);
        let freq_mhz = 8510.0;

        let obs = RadarObservation {
            designation: "6489-BISTATIC".into(),
            epoch,
            kind: RadarMeasurementKind::DopplerHz,
            value: 0.0,
            sigma: 0.35,
            freq_mhz,
            tx_code: "253".into(),
            rx_code: "255".into(),
            active: true,
        };
        let pred = predict_radar_observation(&state, epoch, &obs, &prop, &ephem, &cat).unwrap();
        let dt = 2.0_f64.powi(-11);
        let delay_days_at = |off: f64| -> f64 {
            let mut o = obs.clone();
            o.epoch = epoch.add_days(off);
            predict_radar_observation(&state, epoch, &o, &prop, &ephem, &cat)
                .unwrap()
                .delay_us
                / (DAY_SEC * 1e6)
        };
        let dtau_fd = (8.0 * (delay_days_at(dt) - delay_days_at(-dt))
            - (delay_days_at(2.0 * dt) - delay_days_at(-2.0 * dt)))
            / (12.0 * dt);
        let dop_fd = -(freq_mhz * 1e6) * dtau_fd;
        assert!(
            (pred.doppler_hz - dop_fd).abs() < 2e-3,
            "intercontinental bistatic Doppler ({:.6}) vs FD ({:.6})",
            pred.doppler_hz,
            dop_fd
        );
        // Proper delay differs from raw coordinate light-time by the topocentric TDB-TT offset (~1-3 us).
        let coord_us = (pred.tau_up_days + pred.tau_down_days) * DAY_SEC * 1e6;
        assert!(
            (pred.delay_us - coord_us).abs() > 0.1,
            "expected nonzero bistatic proper-time delay shift, got {:.6} us",
            pred.delay_us - coord_us
        );

        // Passing an EopTable with nonzero DUT1 must measurably shift the radar delay.
        let eop = EopTable::from_records(vec![statorb_ephem::EopRecord {
            mjd_utc: 49_883.0,
            xp_arcsec: 0.256,
            yp_arcsec: 0.441,
            dut1_sec: 0.5,
        }])
        .unwrap();
        let pred_eop =
            predict_radar_observation_eop(&state, epoch, &obs, &prop, &ephem, &cat, Some(&eop))
                .unwrap();
        assert!(
            (pred_eop.delay_us - pred.delay_us).abs() > 0.05,
            "expected nonzero DUT1 radar delay shift, got {:.6} us",
            pred_eop.delay_us - pred.delay_us
        );
    }
}
