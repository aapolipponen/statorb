//! MPC observatory catalog and Earth orientation (IAU 2000/2006).
//!
//! # Earth orientation model
//!
//! A station fixed on the rotating Earth (terrestrial frame, polar motion neglected) is
//! mapped to the GCRS / ICRF-aligned J2000 equator with the classical equinox-based chain
//!
//! ```text
//! r_GCRS = (R3(GAST) * N * P * B)^T * r_TIRS
//! ```
//!
//! * `B`: IAU 2000 frame bias (GCRS -> J2000 mean equator, ~23 mas),
//! * `P`: IAU 2006 (Capitaine et al. 2003, "P03") precession from the classical angles
//!   `zeta_A`, `z_A`, `theta_A`,
//! * `N`: nutation from the leading terms of IAU 2000B (`dpsi`, `deps`, ~1 mas truncation),
//! * `GAST = GMST_2006 + equation of the equinoxes`, with `GMST_2006 = ERA + polynomial` and the
//!   IAU 2000 Earth Rotation Angle `ERA = 2 pi (0.7790572732640 + 1.00273781191135448 Du)`.
//!
//! The internal model error is at the centimetre level on the Earth's surface; the overall
//! accuracy is dominated by UT1: `observatory_geocentric_state` takes UT1 = UTC (|UT1-UTC| < 0.9 s,
//! i.e. up to ~400 m along the equator). Pass the IERS `DUT1` to
//! [`observatory_geocentric_state_dut1`] to reach the sub-metre level (polar motion,
//! ~10 m, is still neglected). Velocities are `omega x r` with the exact GAST rate and are
//! accurate to well below 1 mm/s.

use crate::{Body, EopTable, Observatory, ObserverState, PlanetaryEphemeris};
use statorb_core::constants::{
    ARCSEC_TO_RAD, DAY_SEC, EARTH_RADIUS_AU, JULIAN_CENTURY_DAYS, MJD_J2000, TWO_PI,
};
use statorb_core::{Epoch, Frame, Mat3, Result, StatOrbError, Vec3, Vec6};
use std::collections::HashMap;
use std::path::Path;

// ---------------------------------------------------------------------------------------------
// Earth orientation
// ---------------------------------------------------------------------------------------------

/// Julian centuries of TT since J2000.0.
#[inline]
fn centuries_tt(mjd_tt: f64) -> f64 {
    (mjd_tt - MJD_J2000) / JULIAN_CENTURY_DAYS
}

/// IAU 2000 Earth Rotation Angle (radians, in [0, 2 pi)) for a UT1 MJD.
pub fn earth_rotation_angle(mjd_ut1: f64) -> f64 {
    let du = mjd_ut1 - MJD_J2000;
    // 1.00273781191135448 * Du = Du + 0.00273781191135448 * Du; whole days drop out mod 1.
    let turns = du.rem_euclid(1.0) + 0.779_057_273_264_0 + 0.002_737_811_911_354_5 * du;
    (TWO_PI * turns).rem_euclid(TWO_PI)
}

/// Rate of the Earth Rotation Angle in radians per UT1 day.
pub const ERA_RATE_RAD_DAY: f64 = TWO_PI * 1.002_737_811_911_354_5;

/// IAU 2006 mean obliquity of the ecliptic (radians) at a TT MJD.
pub fn mean_obliquity_iau2006(mjd_tt: f64) -> f64 {
    let t = centuries_tt(mjd_tt);
    (84_381.406
        + t * (-46.836_769
            + t * (-0.000_183_1
                + t * (0.002_003_40 + t * (-0.000_000_576 + t * -0.000_000_043_4)))))
        * ARCSEC_TO_RAD
}

/// IAU 2006 (P03) precession matrix: J2000 mean equator & equinox -> mean equator & equinox of date.
pub fn precession_matrix_iau2006(mjd_tt: f64) -> Mat3 {
    let t = centuries_tt(mjd_tt);
    let zeta = (2.650_545
        + t * (2_306.083_227
            + t * (0.298_849_9
                + t * (0.018_018_28 + t * (-0.000_005_971 + t * -0.000_000_317_3)))))
        * ARCSEC_TO_RAD;
    let z = (-2.650_545
        + t * (2_306.077_181
            + t * (1.092_734_8
                + t * (0.018_268_37 + t * (-0.000_028_596 + t * -0.000_000_290_4)))))
        * ARCSEC_TO_RAD;
    let theta = (t
        * (2_004.191_903
            + t * (-0.429_493_4
                + t * (-0.041_822_64 + t * (-0.000_007_089 + t * -0.000_000_127_4)))))
        * ARCSEC_TO_RAD;
    Mat3::rot_z(-z)
        .mul_mat(Mat3::rot_y(theta))
        .mul_mat(Mat3::rot_z(-zeta))
}

/// IAU 2000 frame-bias matrix: GCRS -> J2000 mean equator & equinox.
pub fn frame_bias_matrix() -> Mat3 {
    let dpsi_bias = -0.041_775 * ARCSEC_TO_RAD;
    let deps_bias = -0.006_819_2 * ARCSEC_TO_RAD;
    let dra0 = -0.014_6 * ARCSEC_TO_RAD;
    let eps0 = 84_381.448 * ARCSEC_TO_RAD;
    Mat3::rot_x(-deps_bias)
        .mul_mat(Mat3::rot_y(dpsi_bias * eps0.sin()))
        .mul_mat(Mat3::rot_z(dra0))
}

/// Leading luni-solar nutation terms. Columns: multipliers of (l, l', F, D, Omega), then
/// `dpsi` sin amplitude, its T rate, `dpsi` cos amplitude, `deps` cos amplitude, its T rate,
/// `deps` sin amplitude, all in units of 0.1 microarcsec. The first 20 rows are the IAU 2000B
/// values; the remaining 0.7-4.8 mas rows carry the IAU 1980 amplitudes (no out-of-phase part).
type NutationRow = (i8, i8, i8, i8, i8, f64, f64, f64, f64, f64, f64);
const NUTATION_TERMS: [NutationRow; 37] = [
    (
        0,
        0,
        0,
        0,
        1,
        -172064161.0,
        -174666.0,
        33386.0,
        92052331.0,
        9086.0,
        15377.0,
    ),
    (
        0,
        0,
        2,
        -2,
        2,
        -13170906.0,
        -1675.0,
        -13696.0,
        5730336.0,
        -3015.0,
        -4587.0,
    ),
    (
        0, 0, 2, 0, 2, -2276413.0, -234.0, 2796.0, 978459.0, -485.0, 1374.0,
    ),
    (
        0, 0, 0, 0, 2, 2074554.0, 207.0, -698.0, -897492.0, 470.0, -291.0,
    ),
    (
        0, 1, 0, 0, 0, 1475877.0, -3633.0, 11817.0, 73871.0, -184.0, -1924.0,
    ),
    (
        0, 1, 2, -2, 2, -516821.0, 1226.0, -524.0, 224386.0, -677.0, -174.0,
    ),
    (1, 0, 0, 0, 0, 711159.0, 73.0, -872.0, -6750.0, 0.0, 358.0),
    (
        0, 0, 2, 0, 1, -387298.0, -367.0, 380.0, 200728.0, 18.0, 318.0,
    ),
    (
        1, 0, 2, 0, 2, -301461.0, -36.0, 816.0, 129025.0, -63.0, 367.0,
    ),
    (
        0, -1, 2, -2, 2, 215829.0, -494.0, 111.0, -95929.0, 299.0, 132.0,
    ),
    (0, 0, 2, -2, 1, 128227.0, 137.0, 181.0, -68982.0, -9.0, 39.0),
    (-1, 0, 2, 0, 2, 123457.0, 11.0, 19.0, -53311.0, 32.0, -4.0),
    (-1, 0, 0, 2, 0, 156994.0, 10.0, -168.0, -1235.0, 0.0, 82.0),
    (1, 0, 0, 0, 1, 63110.0, 63.0, 27.0, -33228.0, 0.0, -9.0),
    (-1, 0, 0, 0, 1, -57976.0, -63.0, -189.0, 31429.0, 0.0, -75.0),
    (-1, 0, 2, 2, 2, -59641.0, -11.0, 149.0, 25543.0, -11.0, 66.0),
    (1, 0, 2, 0, 1, -51613.0, -42.0, 129.0, 26366.0, 0.0, 78.0),
    (-2, 0, 2, 0, 1, 45893.0, 50.0, 31.0, -24236.0, -10.0, 20.0),
    (0, 0, 0, 2, 0, 63384.0, 11.0, -150.0, -1220.0, 0.0, 29.0),
    (0, 0, 2, 2, 2, -38571.0, -1.0, 158.0, 16452.0, -11.0, 68.0),
    (2, 0, 0, -2, 0, 48000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (2, 0, 2, 0, 2, -31000.0, 0.0, 0.0, 13000.0, 0.0, 0.0),
    (2, 0, 0, 0, 0, 29000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (1, 0, 2, -2, 2, 29000.0, 0.0, 0.0, -12000.0, 0.0, 0.0),
    (0, 0, 2, 0, 0, 26000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0, 0, 2, -2, 0, -22000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1, 0, 2, 0, 1, 21000.0, 0.0, 0.0, -10000.0, 0.0, 0.0),
    (0, 2, 0, 0, 0, 17000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0, 2, 2, -2, 2, -16000.0, 0.0, 0.0, 7000.0, 0.0, 0.0),
    (-1, 0, 0, 2, 1, 16000.0, 0.0, 0.0, -8000.0, 0.0, 0.0),
    (0, 1, 0, 0, 1, -15000.0, 0.0, 0.0, 9000.0, 0.0, 0.0),
    (1, 0, 0, -2, 1, -13000.0, 0.0, 0.0, 7000.0, 0.0, 0.0),
    (0, -1, 0, 0, 1, -12000.0, 0.0, 0.0, 6000.0, 0.0, 0.0),
    (2, 0, -2, 0, 0, 11000.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (-1, 0, 2, 2, 1, -10000.0, 0.0, 0.0, 5000.0, 0.0, 0.0),
    (1, 0, 2, 2, 2, -8000.0, 0.0, 0.0, 3000.0, 0.0, 0.0),
    (0, -1, 2, 0, 2, -7000.0, 0.0, 0.0, 3000.0, 0.0, 0.0),
];

/// Nutation in longitude and obliquity `(dpsi, deps)` in radians from the leading IAU 2000B
/// luni-solar terms plus the IAU 2000B fixed planetary offsets (truncation error ~1 mas).
pub fn nutation_iau2000b_truncated(mjd_tt: f64) -> (f64, f64) {
    let t = centuries_tt(mjd_tt);
    // Delaunay fundamental arguments (IERS Conventions 2003, linear part as used by IAU 2000B).
    let el = (485_868.249_036 + 1_717_915_923.217_8 * t) * ARCSEC_TO_RAD;
    let elp = (1_287_104.793_05 + 129_596_581.048_1 * t) * ARCSEC_TO_RAD;
    let f = (335_779.526_232 + 1_739_527_262.847_8 * t) * ARCSEC_TO_RAD;
    let d = (1_072_260.703_69 + 1_602_961_601.209_0 * t) * ARCSEC_TO_RAD;
    let om = (450_160.398_036 - 6_962_890.543_1 * t) * ARCSEC_TO_RAD;
    let mut dpsi = 0.0;
    let mut deps = 0.0;
    for &(nl, nlp, nf, nd, nom, ps, pst, pc, ec, ect, es) in NUTATION_TERMS.iter() {
        let arg =
            nl as f64 * el + nlp as f64 * elp + nf as f64 * f + nd as f64 * d + nom as f64 * om;
        let (s, c) = arg.sin_cos();
        dpsi += (ps + pst * t) * s + pc * c;
        deps += (ec + ect * t) * c + es * s;
    }
    // 0.1 microarcsec -> arcsec, plus the IAU 2000B planetary offsets (-0.135 mas, +0.388 mas).
    let dpsi = dpsi * 1e-7 - 0.000_135;
    let deps = deps * 1e-7 + 0.000_388;
    (dpsi * ARCSEC_TO_RAD, deps * ARCSEC_TO_RAD)
}

/// Nutation matrix: mean equator & equinox of date -> true equator & equinox of date.
pub fn nutation_matrix(mjd_tt: f64) -> Mat3 {
    let eps = mean_obliquity_iau2006(mjd_tt);
    let (dpsi, deps) = nutation_iau2000b_truncated(mjd_tt);
    Mat3::rot_x(-(eps + deps))
        .mul_mat(Mat3::rot_z(-dpsi))
        .mul_mat(Mat3::rot_x(eps))
}

/// IAU 2006 Greenwich Mean Sidereal Time (radians, [0, 2 pi)).
pub fn gmst_iau2006(mjd_ut1: f64, mjd_tt: f64) -> f64 {
    let t = centuries_tt(mjd_tt);
    let poly = (0.014_506
        + t * (4_612.156_534
            + t * (1.391_581_7
                + t * (-0.000_000_44 + t * (-0.000_029_956 + t * -0.000_000_036_8)))))
        * ARCSEC_TO_RAD;
    (earth_rotation_angle(mjd_ut1) + poly).rem_euclid(TWO_PI)
}

/// Greenwich Apparent Sidereal Time (radians): GMST + equation of the equinoxes
/// (`dpsi cos(eps_A)` plus the two leading complementary terms).
pub fn gast_iau2006(mjd_ut1: f64, mjd_tt: f64) -> f64 {
    let eps = mean_obliquity_iau2006(mjd_tt);
    let (dpsi, _) = nutation_iau2000b_truncated(mjd_tt);
    let t = centuries_tt(mjd_tt);
    let om = (450_160.398_036 - 6_962_890.543_1 * t) * ARCSEC_TO_RAD;
    let ct = (0.002_640_96 * om.sin() + 0.000_063_52 * (2.0 * om).sin()) * ARCSEC_TO_RAD;
    (gmst_iau2006(mjd_ut1, mjd_tt) + dpsi * eps.cos() + ct).rem_euclid(TWO_PI)
}

/// Celestial (GCRS) -> true equator & equinox of date: `N * P * B`.
pub fn celestial_to_true_of_date(mjd_tt: f64) -> Mat3 {
    nutation_matrix(mjd_tt)
        .mul_mat(precession_matrix_iau2006(mjd_tt))
        .mul_mat(frame_bias_matrix())
}

/// Polar motion matrix mapping terrestrial ITRS coordinates to the Terrestrial Intermediate
/// Reference System (TIRS): `r_TIRS = W * r_ITRS` (IERS Conventions 2010 Eq. 5.3, neglecting
/// the tiny TIO locator `s'` ~ 47 µas/cy).
///
/// In `statorb_core::Mat3`'s passive/SOFA frame-rotation convention (`rot_x = R1`, `rot_y = R2`),
/// `W = R2(xp) * R1(yp) = (R1(-yp) * R2(-xp))^T`, which matches the active rotation
/// `R_x(-yp) * R_y(-xp)` to first order and maps the Celestial Intermediate Pole
/// `(sin xp, -sin yp, ...)` in ITRS onto `+Z_TIRS`.
pub fn polar_motion_matrix(xp_rad: f64, yp_rad: f64) -> Mat3 {
    Mat3::rot_y(xp_rad).mul_mat(Mat3::rot_x(yp_rad))
}

// ---------------------------------------------------------------------------------------------
// Observatories
// ---------------------------------------------------------------------------------------------

/// True when the record has no parallax constants (space-based / roving observer codes).
pub fn is_space_based(obs: &Observatory) -> bool {
    !(obs.lon_east_rad.is_finite() && obs.rho_cos_phi.is_finite() && obs.rho_sin_phi.is_finite())
}

/// Earth-fixed (terrestrial) station vector in AU from the MPC parallax constants.
pub fn observatory_terrestrial_position(obs: &Observatory) -> Result<Vec3> {
    if is_space_based(obs) {
        return Err(StatOrbError::InvalidArgument(format!(
            "observatory {} has no parallax constants (space-based); supply its state explicitly",
            obs.code
        )));
    }
    let (sl, cl) = obs.lon_east_rad.sin_cos();
    Ok(Vec3::new(obs.rho_cos_phi * cl, obs.rho_cos_phi * sl, obs.rho_sin_phi) * EARTH_RADIUS_AU)
}

/// Geocentric position (AU) and velocity (AU/day) of an Earth-fixed observatory in the J2000
/// `frame`, taking UT1 = UTC. See [`observatory_geocentric_state_dut1`].
pub fn observatory_geocentric_state(obs: &Observatory, epoch: Epoch, frame: Frame) -> Result<Vec6> {
    observatory_geocentric_state_dut1(obs, epoch, frame, 0.0)
}

/// Map a TIRS station position vector (AU) to a geocentric state in the requested J2000 `frame`.
fn terrestrial_tirs_to_geocentric(r_tirs: Vec3, epoch: Epoch, frame: Frame, dut1_sec: f64) -> Vec6 {
    let mjd_tt = epoch.mjd_tt();
    let mjd_ut1 = epoch.mjd_utc() + dut1_sec / DAY_SEC;
    let gast = gast_iau2006(mjd_ut1, mjd_tt);
    // GAST rate per TT day: ERA rate + GMST polynomial rate (UT1 and TT tick at the same rate here).
    let t = centuries_tt(mjd_tt);
    let poly_rate = (4_612.156_534 + 2.0 * 1.391_581_7 * t) * ARCSEC_TO_RAD / JULIAN_CENTURY_DAYS;
    let omega = ERA_RATE_RAD_DAY + poly_rate;

    // TIRS -> true of date (active rotation by +GAST about z).
    let r_tod = Mat3::rot_z(gast).transpose().mul_vec(r_tirs);
    let v_tod = Vec3::Z.cross(r_tod) * omega;
    let m = celestial_to_true_of_date(mjd_tt).transpose();
    let r = m.mul_vec(r_tod);
    let v = m.mul_vec(v_tod);
    Vec6::from_pos_vel(
        Frame::rotate_vec3(r, Frame::Equatorial, frame),
        Frame::rotate_vec3(v, Frame::Equatorial, frame),
    )
}

/// Geocentric position (AU) and velocity (AU/day) of an Earth-fixed observatory in the J2000
/// `frame` (`Equatorial` = GCRS/ICRF axes, `Ecliptic` = J2000 ecliptic), with
/// `dut1_sec = UT1 - UTC` in seconds.
pub fn observatory_geocentric_state_dut1(
    obs: &Observatory,
    epoch: Epoch,
    frame: Frame,
    dut1_sec: f64,
) -> Result<Vec6> {
    let r_ter = observatory_terrestrial_position(obs)?;
    Ok(terrestrial_tirs_to_geocentric(
        r_ter, epoch, frame, dut1_sec,
    ))
}

/// Geocentric position (AU) and velocity (AU/day) of an Earth-fixed observatory in the J2000
/// `frame` (`Equatorial` = GCRS/ICRF axes, `Ecliptic` = J2000 ecliptic), applying full IERS
/// Earth Orientation Parameters (`DUT1` and polar motion `(x_p, y_p)`) when `eop` is provided.
///
/// When `eop` is `None` (or evaluates to zero `xp`, `yp`, `dut1`), matches
/// [`observatory_geocentric_state`] bit-for-bit.
pub fn observatory_geocentric_state_eop(
    obs: &Observatory,
    epoch: Epoch,
    frame: Frame,
    eop: Option<&EopTable>,
) -> Result<Vec6> {
    let Some(table) = eop else {
        return observatory_geocentric_state(obs, epoch, frame);
    };
    let rec = table.evaluate(epoch.mjd_utc());
    if rec.xp_arcsec == 0.0 && rec.yp_arcsec == 0.0 {
        return observatory_geocentric_state_dut1(obs, epoch, frame, rec.dut1_sec);
    }
    let r_itrs = observatory_terrestrial_position(obs)?;
    let r_tirs = polar_motion_matrix(rec.xp_arcsec * ARCSEC_TO_RAD, rec.yp_arcsec * ARCSEC_TO_RAD)
        .mul_vec(r_itrs);
    Ok(terrestrial_tirs_to_geocentric(
        r_tirs,
        epoch,
        frame,
        rec.dut1_sec,
    ))
}

/// Heliocentric observer state: Earth heliocentric state from `ephem` plus the topocentric
/// offset of `obs` (UT1 = UTC).
pub fn observer_heliocentric_state<E: PlanetaryEphemeris + ?Sized>(
    obs: &Observatory,
    epoch: Epoch,
    ephem: &E,
    frame: Frame,
) -> Result<ObserverState> {
    observer_heliocentric_state_eop(obs, epoch, ephem, frame, None)
}

/// Heliocentric observer state: Earth heliocentric state from `ephem` plus the EOP-corrected
/// topocentric offset of `obs` (applying `DUT1` and polar motion when `eop` is `Some`).
pub fn observer_heliocentric_state_eop<E: PlanetaryEphemeris + ?Sized>(
    obs: &Observatory,
    epoch: Epoch,
    ephem: &E,
    frame: Frame,
    eop: Option<&EopTable>,
) -> Result<ObserverState> {
    let earth = ephem.body_state_heliocentric(Body::Earth, epoch, frame)?;
    let topo = observatory_geocentric_state_eop(obs, epoch, frame, eop)?;
    let sun_bary_vel = ephem.sun_state_barycentric(epoch, frame)?.vel();
    Ok(ObserverState {
        epoch,
        pos_helio: earth.pos() + topo.pos(),
        vel_helio: earth.vel() + topo.vel(),
        frame,
        sun_bary_vel,
    })
}

/// Built-in subset of the MPC list, verbatim MPC `ObsCodes` format.
const BUILTIN_OBSCODES: &str = "\
500   0.000000.000000+0.000000Geocentric
F51 203.744090.936241+0.351543Pan-STARRS 1, Haleakala
G96 249.211280.845107+0.533611University of Arizona Mt. Lemmon Survey
W84 289.193580.865572-0.499793Cerro Tololo-DECam
X05 289.250580.864981-0.500958Simonyi Survey Telescope, Rubin Observatory
T05 203.742990.936236+0.351547ATLAS-HKO, Haleakala
T08 204.423950.943290+0.332467ATLAS-MLO, Mauna Loa
I41 243.140220.836322+0.546875Palomar Mountain--ZTF
568 204.5278 0.94171 +0.33725 Maunakea
696 249.1154 0.85205 +0.52249 Whipple Observatory, Mt. Hopkins
807 289.1941 0.86560 -0.49980 Cerro Tololo Observatory, La Serena
809 289.266260.873440-0.486052European Southern Observatory, La Silla
309 289.595690.909943-0.414336Cerro Paranal
";

/// Catalog of observatories keyed by MPC code.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObservatoryCatalog {
    pub observatories: HashMap<String, Observatory>,
}

/// Byte-range field of a line, trimmed; empty when the line is shorter.
fn field(line: &[u8], start: usize, end: usize) -> &str {
    let end = end.min(line.len());
    if start >= end {
        return "";
    }
    std::str::from_utf8(&line[start..end])
        .map(str::trim)
        .unwrap_or("")
}

impl ObservatoryCatalog {
    /// Empty catalog.
    pub fn new() -> Self {
        Self::default()
    }

    /// Common survey observatories (500, F51, G96, W84, X05, T05, T08, I41, 568, 696, 807, 809, 309).
    pub fn builtin() -> Self {
        Self::from_mpc_str(BUILTIN_OBSCODES).expect("built-in observatory table parses")
    }

    /// Parse an MPC `ObsCodes.html`/`OBSCODE.dat` file. Non-UTF-8 bytes in names are replaced.
    pub fn from_mpc_file(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_mpc_str(&String::from_utf8_lossy(&bytes))
    }

    /// Parse MPC fixed-column observatory records:
    /// columns 1-3 code, 5-13 longitude east (deg), 14-21 `rho cos(phi')`, 22-30 `rho sin(phi')`
    /// (Earth radii), 31- name. Records without parallax constants (space-based codes) are kept
    /// with NaN constants; the geocenter `500` defaults to zeros. Header, HTML and malformed
    /// lines are skipped. Errors when no record at all is found.
    pub fn from_mpc_str(content: &str) -> Result<Self> {
        let mut cat = Self::new();
        for line in content.lines() {
            if let Some(obs) = Self::parse_mpc_line(line) {
                cat.observatories.insert(obs.code.clone(), obs);
            }
        }
        if cat.observatories.is_empty() {
            return Err(StatOrbError::Parse(
                "no MPC observatory records found".into(),
            ));
        }
        Ok(cat)
    }

    /// Parse a single MPC observatory line; `None` for headers and malformed lines.
    pub fn parse_mpc_line(line: &str) -> Option<Observatory> {
        let line = line.trim_end_matches(['\r', '\n']);
        let bytes = line.as_bytes();
        if bytes.len() < 3 || !bytes[..3].iter().all(|b| b.is_ascii_alphanumeric()) {
            return None;
        }
        if bytes.len() > 3 && bytes[3] != b' ' {
            return None;
        }
        let code = field(bytes, 0, 3).to_string();
        let (lon_s, rc_s, rs_s) = (
            field(bytes, 4, 13),
            field(bytes, 13, 21),
            field(bytes, 21, 30),
        );
        let name = if bytes.len() > 30 {
            String::from_utf8_lossy(&bytes[30..]).trim().to_string()
        } else {
            String::new()
        };
        let (lon, rc, rs) = if lon_s.is_empty() && rc_s.is_empty() && rs_s.is_empty() {
            if code == "500" {
                (0.0, 0.0, 0.0)
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            }
        } else {
            (
                lon_s.parse::<f64>().ok()?,
                rc_s.parse::<f64>().ok()?,
                rs_s.parse::<f64>().ok()?,
            )
        };
        Some(Observatory {
            code,
            lon_east_rad: lon.to_radians(),
            rho_cos_phi: rc,
            rho_sin_phi: rs,
            name,
        })
    }

    /// Look up an observatory by code.
    pub fn get(&self, code: &str) -> Result<&Observatory> {
        self.observatories
            .get(code)
            .ok_or_else(|| StatOrbError::UnknownObservatory(code.to_string()))
    }

    /// Whether `code` is present.
    pub fn contains(&self, code: &str) -> bool {
        self.observatories.contains_key(code)
    }

    /// Insert or replace an observatory.
    pub fn insert(&mut self, obs: Observatory) {
        self.observatories.insert(obs.code.clone(), obs);
    }

    /// Add all records of `other`, replacing duplicates.
    pub fn merge(&mut self, other: ObservatoryCatalog) {
        self.observatories.extend(other.observatories);
    }

    /// Number of observatories.
    pub fn len(&self) -> usize {
        self.observatories.len()
    }

    /// True when the catalog is empty.
    pub fn is_empty(&self) -> bool {
        self.observatories.is_empty()
    }

    /// Geocentric state of the observatory `code` (see [`observatory_geocentric_state`]).
    pub fn geocentric_state(&self, code: &str, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        observatory_geocentric_state(self.get(code)?, epoch, frame)
    }
}

#[cfg(test)]
#[allow(clippy::excessive_precision, clippy::needless_range_loop)] // reference values quoted verbatim
mod tests {
    use super::*;
    use statorb_core::constants::AU_KM;
    use statorb_core::TimeScale;

    const AU_M: f64 = AU_KM * 1000.0;

    #[test]
    fn era_gmst_obliquity_reference_values() {
        // IAU SOFA reference values (t_sofa_c): Era00(2400000.5, 54388.0), Gmst06, Obl06.
        assert!((earth_rotation_angle(54_388.0) - 0.402_283_724_002_815_810_2).abs() < 1e-12);
        assert!((gmst_iau2006(53_736.0, 53_736.0) - 1.754_174_971_870_091_203).abs() < 1e-12);
        assert!((mean_obliquity_iau2006(54_388.0) - 0.409_074_922_938_725_820_4).abs() < 1e-14);
    }

    #[test]
    fn bias_precession_matches_sofa_pmat06() {
        // SOFA Pmat06(2400000.5, 50123.9999).
        let r = precession_matrix_iau2006(50_123.999_9).mul_mat(frame_bias_matrix());
        let reference = [
            [
                0.999_999_550_517_600_704_7,
                0.869_540_461_734_820_840_6e-3,
                0.377_973_520_186_558_910_4e-3,
            ],
            [
                -0.869_540_472_377_203_141_4e-3,
                0.999_999_621_949_602_716_1,
                -0.136_175_249_708_027_014_3e-6,
            ],
            [
                -0.377_973_495_703_408_949_0e-3,
                -0.192_488_084_789_445_711_3e-6,
                0.999_999_928_567_997_195_8,
            ],
        ];
        for i in 0..3 {
            for j in 0..3 {
                assert!(
                    (r.0[i][j] - reference[i][j]).abs() < 1e-11,
                    "[{i}][{j}] {} vs {}",
                    r.0[i][j],
                    reference[i][j]
                );
            }
        }
    }

    #[test]
    fn nutation_close_to_iau2000b() {
        // SOFA Nut00b(2400000.5, 53736.0).
        let (dpsi, deps) = nutation_iau2000b_truncated(53_736.0);
        let mas = ARCSEC_TO_RAD / 1000.0;
        assert!(
            (dpsi - -0.963_255_229_114_836_278_3e-5).abs() < 2.0 * mas,
            "dpsi {dpsi}"
        );
        assert!(
            (deps - 0.406_319_710_662_115_936_7e-4).abs() < 2.0 * mas,
            "deps {deps}"
        );
    }

    #[test]
    fn parses_real_mpc_lines() {
        let text = "Code  Long.   cos      sin    Name\n\
000   0.0000 0.62411 +0.77873 Greenwich\n\
F51 203.744090.936241+0.351543Pan-STARRS 1, Haleakala\n\
309 289.595690.909943-0.414336Cerro Paranal\n\
250                           Hubble Space Telescope\n\
C51                           WISE\n\
500   0.000000.000000+0.000000Geocentric\n";
        let cat = ObservatoryCatalog::from_mpc_str(text).unwrap();
        assert_eq!(cat.len(), 6);
        let g = cat.get("000").unwrap();
        assert_eq!(g.name, "Greenwich");
        assert!(g.lon_east_rad.abs() < 1e-15);
        assert!((g.rho_cos_phi - 0.62411).abs() < 1e-15 && (g.rho_sin_phi - 0.77873).abs() < 1e-15);
        let f51 = cat.get("F51").unwrap();
        assert!((f51.lon_east_rad.to_degrees() - 203.74409).abs() < 1e-10);
        assert!((f51.rho_sin_phi - 0.351543).abs() < 1e-15);
        assert_eq!(f51.name, "Pan-STARRS 1, Haleakala");
        let paranal = cat.get("309").unwrap();
        assert!((paranal.rho_sin_phi + 0.414336).abs() < 1e-15);
        assert!(is_space_based(cat.get("250").unwrap()));
        assert_eq!(cat.get("C51").unwrap().name, "WISE");
        assert!(!is_space_based(cat.get("500").unwrap()));
        assert!(matches!(
            cat.get("XXX"),
            Err(StatOrbError::UnknownObservatory(_))
        ));
        let ep = Epoch::from_mjd(60_000.0, TimeScale::Utc);
        assert!(cat.geocentric_state("250", ep, Frame::Equatorial).is_err());
        assert!(ObservatoryCatalog::from_mpc_str("garbage\n<html>\n").is_err());
    }

    #[test]
    fn parses_repository_obscode_file_when_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/OBSCODE.dat");
        if !path.exists() {
            return;
        }
        let cat = ObservatoryCatalog::from_mpc_file(&path).unwrap();
        assert!(cat.len() > 2000, "{}", cat.len());
        let builtin = ObservatoryCatalog::builtin();
        for (code, obs) in &builtin.observatories {
            assert_eq!(cat.get(code).unwrap(), obs, "{code}");
        }
    }

    #[test]
    fn builtin_has_expected_codes() {
        let cat = ObservatoryCatalog::builtin();
        for code in [
            "500", "F51", "G96", "W84", "X05", "T05", "T08", "I41", "568", "696", "807", "809",
            "309",
        ] {
            assert!(cat.contains(code), "{code}");
        }
        let ep = Epoch::from_mjd(60_000.0, TimeScale::Utc);
        let geo = cat.geocentric_state("500", ep, Frame::Equatorial).unwrap();
        assert_eq!(geo, Vec6::ZERO);
    }

    #[test]
    fn station_radius_speed_and_latitude() {
        let cat = ObservatoryCatalog::builtin();
        let obs = cat.get("X05").unwrap();
        let rho = (obs.rho_cos_phi.powi(2) + obs.rho_sin_phi.powi(2)).sqrt() * EARTH_RADIUS_AU;
        for k in 0..10 {
            let ep = Epoch::from_mjd(MJD_J2000 + 0.37 * k as f64, TimeScale::Tt);
            let s = observatory_geocentric_state(obs, ep, Frame::Equatorial).unwrap();
            assert!((s.pos().norm() - rho).abs() * AU_M < 1e-6);
            // Near J2000 the celestial z-axis is the pole to within nutation (~10" -> <0.4 km).
            let z = obs.rho_sin_phi * EARTH_RADIUS_AU;
            assert!((s.pos().z() - z).abs() * AU_KM < 0.5);
            let speed = s.vel().norm() * AU_M / DAY_SEC;
            let expect = ERA_RATE_RAD_DAY / DAY_SEC * obs.rho_cos_phi * EARTH_RADIUS_AU * AU_M;
            assert!((speed - expect).abs() < 1e-3, "{speed} vs {expect}");
            assert!(s.pos().dot(s.vel()).abs() / (s.pos().norm() * s.vel().norm()) < 1e-4);
            let ecl = observatory_geocentric_state(obs, ep, Frame::Ecliptic).unwrap();
            assert!((ecl.pos().norm() - s.pos().norm()).abs() < 1e-18);
        }
    }

    #[test]
    fn station_velocity_matches_finite_difference() {
        let cat = ObservatoryCatalog::builtin();
        let obs = cat.get("F51").unwrap();
        let ep = Epoch::from_mjd(60_123.3, TimeScale::Tt);
        let h = 1e-4; // days (8.64 s)
        let s = observatory_geocentric_state(obs, ep, Frame::Equatorial).unwrap();
        let p1 = observatory_geocentric_state(obs, ep.add_days(h), Frame::Equatorial)
            .unwrap()
            .pos();
        let p0 = observatory_geocentric_state(obs, ep.add_days(-h), Frame::Equatorial)
            .unwrap()
            .pos();
        let fd = (p1 - p0) / (2.0 * h);
        let err_mm_s = (fd - s.vel()).norm() * AU_M * 1000.0 / DAY_SEC;
        assert!(err_mm_s < 0.1, "velocity error {err_mm_s} mm/s");
    }

    #[test]
    fn dut1_shifts_along_rotation() {
        let cat = ObservatoryCatalog::builtin();
        let obs = cat.get("I41").unwrap();
        let ep = Epoch::from_mjd(60_000.0, TimeScale::Utc);
        let a = observatory_geocentric_state_dut1(obs, ep, Frame::Equatorial, 0.0).unwrap();
        let b = observatory_geocentric_state_dut1(obs, ep, Frame::Equatorial, 0.5).unwrap();
        let shift = (b.pos() - a.pos()).norm() * AU_M;
        let expect = a.vel().norm() * AU_M / DAY_SEC * 0.5;
        assert!((shift - expect).abs() < 0.01, "{shift} vs {expect}");
    }

    #[test]
    fn observer_heliocentric_adds_offset() {
        let eph = crate::analytical::AnalyticalEphemeris::new();
        let cat = ObservatoryCatalog::builtin();
        let ep = Epoch::from_mjd(60_000.0, TimeScale::Utc);
        let obs = observer_heliocentric_state(cat.get("G96").unwrap(), ep, &eph, Frame::Ecliptic)
            .unwrap();
        let earth = eph
            .body_state_heliocentric(Body::Earth, ep, Frame::Ecliptic)
            .unwrap();
        let d_km = (obs.pos_helio - earth.pos()).norm() * AU_KM;
        assert!((6_300.0..6_400.0).contains(&d_km), "{d_km}");
        assert_eq!(obs.frame, Frame::Ecliptic);
        assert_eq!(obs.epoch, ep);
    }

    #[test]
    fn polar_motion_shifts_station_by_xp_times_earth_radius() {
        let xp_arcsec = 0.3;
        let xp_rad = xp_arcsec * ARCSEC_TO_RAD;
        let yp_rad = 0.2 * ARCSEC_TO_RAD;
        let w = polar_motion_matrix(xp_rad, yp_rad);

        // Orthogonality check: W^T * W = I.
        let wt_w = w.transpose().mul_mat(w);
        for i in 0..3 {
            for j in 0..3 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((wt_w.0[i][j] - target).abs() < 1e-15);
            }
        }

        // CIP in ITRS ≈ (xp, -yp, 1) must map to (0, 0, 1) in TIRS.
        let cip_itrs = Vec3::new(
            xp_rad.sin(),
            -yp_rad.sin(),
            (1.0 - xp_rad * xp_rad - yp_rad * yp_rad).sqrt(),
        );
        let cip_tirs = w.mul_vec(cip_itrs);
        assert!(cip_tirs.x().abs() < 1e-11, "cip_tirs.x = {}", cip_tirs.x());
        assert!(cip_tirs.y().abs() < 1e-11, "cip_tirs.y = {}", cip_tirs.y());
        assert!((cip_tirs.z() - 1.0).abs() < 1e-11);

        // Station at Greenwich equator (1, 0, 0) * R_E with xp = 0.3", yp = 0:
        // shift should equal xp_rad * R_E (~9.28 m).
        let eq_greenwich = Observatory {
            code: "EQ0".into(),
            lon_east_rad: 0.0,
            rho_cos_phi: 1.0,
            rho_sin_phi: 0.0,
            name: "Equator Greenwich".into(),
        };
        let eop = EopTable::from_records(vec![crate::EopRecord {
            mjd_utc: 60_000.0,
            xp_arcsec,
            yp_arcsec: 0.0,
            dut1_sec: 0.0,
        }])
        .unwrap();
        let ep = Epoch::from_mjd(60_000.0, TimeScale::Utc);
        let s0 = observatory_geocentric_state(&eq_greenwich, ep, Frame::Equatorial).unwrap();
        let s1 = observatory_geocentric_state_eop(&eq_greenwich, ep, Frame::Equatorial, Some(&eop))
            .unwrap();

        let shift_m = (s1.pos() - s0.pos()).norm() * AU_M;
        let expected_m = xp_rad * EARTH_RADIUS_AU * AU_M;
        assert!(
            (shift_m - expected_m).abs() < 1e-5,
            "polar motion shift {shift_m:.4} m vs expected {expected_m:.4} m"
        );
        assert!((9.0..10.0).contains(&shift_m), "shift_m = {shift_m}");

        // Heliocentric EOP variant preserves the exact same shift.
        let eph = crate::analytical::AnalyticalEphemeris::new();
        let h0 = observer_heliocentric_state(&eq_greenwich, ep, &eph, Frame::Equatorial).unwrap();
        let h1 =
            observer_heliocentric_state_eop(&eq_greenwich, ep, &eph, Frame::Equatorial, Some(&eop))
                .unwrap();
        let h_shift_m = (h1.pos_helio - h0.pos_helio).norm() * AU_M;
        assert!((h_shift_m - expected_m).abs() < 1e-4);
    }

    #[test]
    fn zero_eop_matches_geocentric_state_bit_for_bit() {
        let cat = ObservatoryCatalog::builtin();
        let obs = cat.get("F51").unwrap();
        let ep = Epoch::from_mjd(60_123.45, TimeScale::Utc);

        let zero_table = EopTable::from_records(vec![crate::EopRecord {
            mjd_utc: 60_000.0,
            xp_arcsec: 0.0,
            yp_arcsec: 0.0,
            dut1_sec: 0.0,
        }])
        .unwrap();

        for frame in [Frame::Equatorial, Frame::Ecliptic] {
            let base = observatory_geocentric_state(obs, ep, frame).unwrap();
            let none_eop = observatory_geocentric_state_eop(obs, ep, frame, None).unwrap();
            let zero_eop =
                observatory_geocentric_state_eop(obs, ep, frame, Some(&zero_table)).unwrap();

            for i in 0..6 {
                assert_eq!(base.0[i].to_bits(), none_eop.0[i].to_bits());
                assert_eq!(base.0[i].to_bits(), zero_eop.0[i].to_bits());
            }
        }
    }
}
