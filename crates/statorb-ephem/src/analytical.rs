//! Analytical planetary and lunar ephemeris.
//!
//! # Planets
//!
//! Heliocentric planetary orbits use the published JPL approximate Keplerian elements
//! (E. M. Standish, "Keplerian Elements for Approximate Positions of the Major Planets",
//! JPL Solar System Dynamics, 1992/2006):
//!
//! * Table 1, valid 1800 AD - 2050 AD (errors of order 10-1000 arcsec depending on the planet),
//! * Table 2a + 2b, valid 3000 BC - 3000 AD, including the additional mean-anomaly
//!   terms `b T^2 + c cos(f T) + s sin(f T)` for Jupiter through Pluto.
//!
//! Each element is `x(T) = x0 + x_dot * T`, `T` = Julian centuries of TDB since J2000.0,
//! referred to the mean ecliptic and equinox of J2000.0. The position follows from
//! Kepler's equation; the velocity is the *exact analytical time derivative* of that position
//! function, including the (small) contributions of the secular element rates, so the
//! returned velocity is consistent with the returned position to machine precision.
//!
//! # Moon
//!
//! The geocentric Moon is a truncated ELP-2000/82 series in the form given by
//! J. Meeus, *Astronomical Algorithms* (2nd ed., ch. 47): the principal periodic terms in
//! longitude, latitude and distance. Longitude/latitude are referred to the mean ecliptic
//! and equinox of date; they are rotated to the mean equator of date with the IAU 2006 mean
//! obliquity and then to J2000.0 with the IAU 2006 precession matrix. Velocities are
//! the analytical derivatives of the series (the slow rotation of the of-date frame is
//! neglected, an effect below 1e-7 relative).
//!
//! The Earth-Moon barycenter from the planetary elements is split into Earth and Moon with
//! the mass ratio `GM_MOON / (GM_EARTH + GM_MOON)`.

use crate::observatory::{mean_obliquity_iau2006, precession_matrix_iau2006};
use crate::{Body, PlanetaryEphemeris};
use statorb_core::constants::{
    DEG_TO_RAD, GM_EARTH, GM_EMB, GM_JUPITER, GM_MARS, GM_MERCURY, GM_MOON, GM_NEPTUNE, GM_PLUTO,
    GM_SATURN, GM_SUN, GM_URANUS, GM_VENUS, JULIAN_CENTURY_DAYS, MJD_J2000, TWO_PI,
};
use statorb_core::{Epoch, Frame, Mat3, Result, StatOrbError, Vec3, Vec6, AU_KM};
use std::f64::consts::PI;

/// Selection of the Standish element table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StandishTable {
    /// Table 1 inside 1800-2050 AD, Table 2 inside 3000 BC - 3000 AD, error elsewhere.
    #[default]
    Auto,
    /// Table 1 (1800 AD - 2050 AD) only.
    Years1800To2050,
    /// Table 2a/2b (3000 BC - 3000 AD) only.
    Years3000BcTo3000Ad,
}

/// Element row: [a, a_dot, e, e_dot, I, I_dot, L, L_dot, varpi, varpi_dot, Omega, Omega_dot]
/// (AU, AU/cy, -, 1/cy, deg, deg/cy). Order: Mercury, Venus, EMB, Mars, Jupiter, Saturn,
/// Uranus, Neptune, Pluto.
type ElementRow = [f64; 12];

/// Standish Table 1 (1800 AD - 2050 AD).
const TABLE1: [ElementRow; 9] = [
    [
        0.38709927,
        0.00000037,
        0.20563593,
        0.00001906,
        7.00497902,
        -0.00594749,
        252.25032350,
        149472.67411175,
        77.45779628,
        0.16047689,
        48.33076593,
        -0.12534081,
    ],
    [
        0.72333566,
        0.00000390,
        0.00677672,
        -0.00004107,
        3.39467605,
        -0.00078890,
        181.97909950,
        58517.81538729,
        131.60246718,
        0.00268329,
        76.67984255,
        -0.27769418,
    ],
    [
        1.00000261,
        0.00000562,
        0.01671123,
        -0.00004392,
        -0.00001531,
        -0.01294668,
        100.46457166,
        35999.37244981,
        102.93768193,
        0.32327364,
        0.0,
        0.0,
    ],
    [
        1.52371034,
        0.00001847,
        0.09339410,
        0.00007882,
        1.84969142,
        -0.00813131,
        -4.55343205,
        19140.30268499,
        -23.94362959,
        0.44441088,
        49.55953891,
        -0.29257343,
    ],
    [
        5.20288700,
        -0.00011607,
        0.04838624,
        -0.00013253,
        1.30439695,
        -0.00183714,
        34.39644051,
        3034.74612775,
        14.72847983,
        0.21252668,
        100.47390909,
        0.20469106,
    ],
    [
        9.53667594,
        -0.00125060,
        0.05386179,
        -0.00050991,
        2.48599187,
        0.00193609,
        49.95424423,
        1222.49362201,
        92.59887831,
        -0.41897216,
        113.66242448,
        -0.28867794,
    ],
    [
        19.18916464,
        -0.00196176,
        0.04725744,
        -0.00004397,
        0.77263783,
        -0.00242939,
        313.23810451,
        428.48202785,
        170.95427630,
        0.40805281,
        74.01692503,
        0.04240589,
    ],
    [
        30.06992276,
        0.00026291,
        0.00859048,
        0.00005105,
        1.77004347,
        0.00035372,
        -55.12002969,
        218.45945325,
        44.96476227,
        -0.32241464,
        131.78422574,
        -0.00508664,
    ],
    [
        39.48211675,
        -0.00031596,
        0.24882730,
        0.00005170,
        17.14001206,
        0.00004818,
        238.92903833,
        145.20780515,
        224.06891629,
        -0.04062942,
        110.30393684,
        -0.01183482,
    ],
];

/// Standish Table 2a (3000 BC - 3000 AD).
const TABLE2: [ElementRow; 9] = [
    [
        0.38709843,
        0.00000000,
        0.20563661,
        0.00002123,
        7.00559432,
        -0.00590158,
        252.25166724,
        149472.67486623,
        77.45771895,
        0.15940013,
        48.33961819,
        -0.12214182,
    ],
    [
        0.72332102,
        -0.00000026,
        0.00676399,
        -0.00005107,
        3.39777545,
        0.00043494,
        181.97970850,
        58517.81560260,
        131.76755713,
        0.05679648,
        76.67261496,
        -0.27274174,
    ],
    [
        1.00000018,
        -0.00000003,
        0.01673163,
        -0.00003661,
        -0.00054346,
        -0.01337178,
        100.46691572,
        35999.37306329,
        102.93005885,
        0.31795260,
        -5.11260389,
        -0.24123856,
    ],
    [
        1.52371243,
        0.00000097,
        0.09336511,
        0.00009149,
        1.85181869,
        -0.00724757,
        -4.56813164,
        19140.29934243,
        -23.91744784,
        0.45223625,
        49.71320984,
        -0.26852431,
    ],
    [
        5.20248019,
        -0.00002864,
        0.04853590,
        0.00018026,
        1.29861416,
        -0.00322699,
        34.33479152,
        3034.90371757,
        14.27495244,
        0.18199196,
        100.29282654,
        0.13024619,
    ],
    [
        9.54149883,
        -0.00003065,
        0.05550825,
        -0.00032044,
        2.49424102,
        0.00451969,
        50.07571329,
        1222.11494724,
        92.86136063,
        0.54179478,
        113.63998702,
        -0.25015002,
    ],
    [
        19.18797948,
        -0.00020455,
        0.04685740,
        -0.00001550,
        0.77298127,
        -0.00180155,
        314.20276625,
        428.49512595,
        172.43404441,
        0.09266985,
        73.96250215,
        0.05739699,
    ],
    [
        30.06952752,
        0.00006447,
        0.00895439,
        0.00000818,
        1.77005520,
        0.00022400,
        304.22289287,
        218.46515314,
        46.68158724,
        0.01009938,
        131.78635853,
        -0.00606302,
    ],
    [
        39.48686035,
        0.00449751,
        0.24885238,
        0.00006016,
        17.14104260,
        0.00000501,
        238.96535011,
        145.18042903,
        224.09702598,
        -0.00968827,
        110.30167986,
        -0.00809981,
    ],
];

/// Standish Table 2b extra mean-anomaly terms [b (deg/cy^2), c (deg), s (deg), f (deg/cy)]
/// for Jupiter, Saturn, Uranus, Neptune, Pluto.
const TABLE2B: [[f64; 4]; 5] = [
    [-0.00012452, 0.06064060, -0.35635438, 38.35125000],
    [0.00025899, -0.13434469, 0.87320147, 38.35125000],
    [0.00058331, -0.97731848, 0.17689245, 7.67025000],
    [-0.00041348, 0.68346318, -0.10162547, 7.67025000],
    [-0.01262724, 0.0, 0.0, 0.0],
];

/// Fraction of the Earth-Moon barycenter offset carried by the Earth: `GM_MOON / (GM_EARTH + GM_MOON)`.
pub const MOON_EMB_MASS_RATIO: f64 = GM_MOON / (GM_EARTH + GM_MOON);

/// Built-in analytical ephemeris (Standish planets + truncated ELP/Meeus Moon).
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalyticalEphemeris {
    table: StandishTable,
}

/// Index of a planet in the Standish tables, or `None` for Sun / Earth / Moon.
fn planet_index(body: Body) -> Option<usize> {
    match body {
        Body::Mercury => Some(0),
        Body::Venus => Some(1),
        Body::EarthMoonBarycenter => Some(2),
        Body::Mars => Some(3),
        Body::Jupiter => Some(4),
        Body::Saturn => Some(5),
        Body::Uranus => Some(6),
        Body::Neptune => Some(7),
        Body::Pluto => Some(8),
        Body::Sun | Body::Earth | Body::Moon => None,
    }
}

/// Solve the elliptic Kepler equation `E - e sin E = M` (radians) by Newton iteration.
pub(crate) fn solve_kepler(m: f64, e: f64) -> Result<f64> {
    if !(0.0..1.0).contains(&e) {
        return Err(StatOrbError::InvalidArgument(format!(
            "elliptic Kepler equation needs 0 <= e < 1, got {e}"
        )));
    }
    let m = (m + PI).rem_euclid(TWO_PI) - PI;
    let mut ea = if e < 0.8 { m } else { PI.copysign(m) };
    for _ in 0..50 {
        let f = ea - e * ea.sin() - m;
        let fp = 1.0 - e * ea.cos();
        let d = f / fp;
        ea -= d;
        if d.abs() < 1e-15 {
            return Ok(ea);
        }
    }
    Err(StatOrbError::ConvergenceFailure(format!(
        "Kepler equation did not converge (M={m}, e={e})"
    )))
}

impl AnalyticalEphemeris {
    /// Analytical ephemeris with automatic table selection.
    pub fn new() -> Self {
        Self {
            table: StandishTable::Auto,
        }
    }

    /// Analytical ephemeris forcing a particular Standish table.
    pub fn with_table(table: StandishTable) -> Self {
        Self { table }
    }

    /// Resolve the table for `t` Julian centuries past J2000 (TDB).
    fn resolve_table(&self, t: f64) -> Result<bool> {
        // Returns true for Table 1, false for Table 2.
        let in1 = (-2.0..=0.5).contains(&t);
        let in2 = (-50.0..=10.0).contains(&t);
        match self.table {
            StandishTable::Auto if in1 => Ok(true),
            StandishTable::Auto if in2 => Ok(false),
            StandishTable::Years1800To2050 if in1 => Ok(true),
            StandishTable::Years3000BcTo3000Ad if in2 => Ok(false),
            _ => Err(StatOrbError::Ephemeris(format!(
                "epoch T = {t:.4} Julian centuries from J2000 is outside the validity range of {:?}",
                self.table
            ))),
        }
    }

    /// Heliocentric position (AU) and velocity (AU/day) of a Standish planet in the
    /// J2000 ecliptic frame at `t` Julian centuries (TDB) past J2000.
    fn planet_ecliptic(&self, idx: usize, t: f64) -> Result<(Vec3, Vec3)> {
        let table1 = self.resolve_table(t)?;
        let row = if table1 { &TABLE1[idx] } else { &TABLE2[idx] };
        let cy = JULIAN_CENTURY_DAYS;

        let a = row[0] + row[1] * t;
        let a_dot = row[1] / cy;
        let e = row[2] + row[3] * t;
        let e_dot = row[3] / cy;
        let inc = (row[4] + row[5] * t) * DEG_TO_RAD;
        let inc_dot = row[5] * DEG_TO_RAD / cy;
        let l_deg = row[6] + row[7] * t;
        let varpi_deg = row[8] + row[9] * t;
        let node = (row[10] + row[11] * t) * DEG_TO_RAD;
        let node_dot = row[11] * DEG_TO_RAD / cy;

        // Mean anomaly (deg) and its rate (deg/cy).
        let mut m_deg = l_deg - varpi_deg;
        let mut m_dot_deg = row[7] - row[9];
        if !table1 && idx >= 4 {
            let [b, c, s, f] = TABLE2B[idx - 4];
            let ft = f * t * DEG_TO_RAD;
            m_deg += b * t * t + c * ft.cos() + s * ft.sin();
            m_dot_deg += 2.0 * b * t + (-c * ft.sin() + s * ft.cos()) * f * DEG_TO_RAD;
        }
        let m = m_deg * DEG_TO_RAD;
        let m_dot = m_dot_deg * DEG_TO_RAD / cy;
        let omega = (varpi_deg * DEG_TO_RAD) - node; // argument of perihelion
        let omega_dot = row[9] * DEG_TO_RAD / cy - node_dot;

        // Kepler equation and its time derivative.
        let ea = solve_kepler(m, e)?;
        let (se, ce) = ea.sin_cos();
        let ea_dot = (m_dot + e_dot * se) / (1.0 - e * ce);

        // Orbital-plane coordinates and derivatives.
        let s = (1.0 - e * e).sqrt();
        let s_dot = -e * e_dot / s;
        let xp = a * (ce - e);
        let yp = a * s * se;
        let xp_dot = a_dot * (ce - e) + a * (-se * ea_dot - e_dot);
        let yp_dot = a_dot * s * se + a * s_dot * se + a * s * ce * ea_dot;

        // Orientation unit vectors P (to perihelion) and Q (90 deg ahead in the orbit plane).
        let (sw, cw) = omega.sin_cos();
        let (sn, cn) = node.sin_cos();
        let (si, ci) = inc.sin_cos();
        let p = Vec3::new(cw * cn - sw * sn * ci, cw * sn + sw * cn * ci, sw * si);
        let q = Vec3::new(-sw * cn - cw * sn * ci, -sw * sn + cw * cn * ci, cw * si);
        // Partial derivatives of P and Q with respect to omega, node and inclination.
        let dp_dw = q;
        let dq_dw = -p;
        let dp_dn = Vec3::new(-p.y(), p.x(), 0.0);
        let dq_dn = Vec3::new(-q.y(), q.x(), 0.0);
        let dp_di = Vec3::new(sw * sn * si, -sw * cn * si, sw * ci);
        let dq_di = Vec3::new(cw * sn * si, -cw * cn * si, cw * ci);
        let p_dot = dp_dw * omega_dot + dp_dn * node_dot + dp_di * inc_dot;
        let q_dot = dq_dw * omega_dot + dq_dn * node_dot + dq_di * inc_dot;

        let pos = p * xp + q * yp;
        let vel = p * xp_dot + q * yp_dot + p_dot * xp + q_dot * yp;
        Ok((pos, vel))
    }

    /// Heliocentric J2000-ecliptic state of any supported body.
    fn body_ecliptic(&self, body: Body, epoch: Epoch) -> Result<(Vec3, Vec3)> {
        let t = (epoch.mjd_tdb() - MJD_J2000) / JULIAN_CENTURY_DAYS;
        match body {
            Body::Sun => Ok((Vec3::ZERO, Vec3::ZERO)),
            Body::Earth | Body::Moon => {
                let (emb_r, emb_v) = self.planet_ecliptic(2, t)?;
                let (mr, mv) = moon_geocentric(epoch, Frame::Ecliptic);
                if body == Body::Earth {
                    Ok((
                        emb_r - mr * MOON_EMB_MASS_RATIO,
                        emb_v - mv * MOON_EMB_MASS_RATIO,
                    ))
                } else {
                    let f = 1.0 - MOON_EMB_MASS_RATIO;
                    Ok((emb_r + mr * f, emb_v + mv * f))
                }
            }
            _ => {
                let idx = planet_index(body).expect("planet body");
                self.planet_ecliptic(idx, t)
            }
        }
    }
}

impl PlanetaryEphemeris for AnalyticalEphemeris {
    fn body_state_heliocentric(&self, body: Body, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        let (r, v) = self.body_ecliptic(body, epoch)?;
        Ok(Vec6::from_pos_vel(
            Frame::rotate_vec3(r, Frame::Ecliptic, frame),
            Frame::rotate_vec3(v, Frame::Ecliptic, frame),
        ))
    }

    /// Barycentric Sun from the mass-weighted heliocentric planets:
    /// `r_sun = -sum(m_i r_i) / (M_sun + sum(m_i))` (Earth+Moon taken as the EMB).
    fn sun_state_barycentric(&self, epoch: Epoch, frame: Frame) -> Result<Vec6> {
        const MASSIVE: [(Body, f64); 9] = [
            (Body::Mercury, GM_MERCURY),
            (Body::Venus, GM_VENUS),
            (Body::EarthMoonBarycenter, GM_EMB),
            (Body::Mars, GM_MARS),
            (Body::Jupiter, GM_JUPITER),
            (Body::Saturn, GM_SATURN),
            (Body::Uranus, GM_URANUS),
            (Body::Neptune, GM_NEPTUNE),
            (Body::Pluto, GM_PLUTO),
        ];
        let mut total = GM_SUN;
        let mut r = Vec3::ZERO;
        let mut v = Vec3::ZERO;
        for (body, gm) in MASSIVE {
            let (ri, vi) = self.body_ecliptic(body, epoch)?;
            r += ri * gm;
            v += vi * gm;
            total += gm;
        }
        let r = -(r / total);
        let v = -(v / total);
        Ok(Vec6::from_pos_vel(
            Frame::rotate_vec3(r, Frame::Ecliptic, frame),
            Frame::rotate_vec3(v, Frame::Ecliptic, frame),
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Moon: truncated ELP-2000/82 (Meeus ch. 47 form)
// ---------------------------------------------------------------------------------------------

/// Longitude and distance terms: multipliers of (D, M, M', F), sum-l coefficient (1e-6 deg),
/// sum-r coefficient (1e-3 km).
const MOON_LR: [(i8, i8, i8, i8, f64, f64); 60] = [
    (0, 0, 1, 0, 6288774.0, -20905355.0),
    (2, 0, -1, 0, 1274027.0, -3699111.0),
    (2, 0, 0, 0, 658314.0, -2955968.0),
    (0, 0, 2, 0, 213618.0, -569925.0),
    (0, 1, 0, 0, -185116.0, 48888.0),
    (0, 0, 0, 2, -114332.0, -3149.0),
    (2, 0, -2, 0, 58793.0, 246158.0),
    (2, -1, -1, 0, 57066.0, -152138.0),
    (2, 0, 1, 0, 53322.0, -170733.0),
    (2, -1, 0, 0, 45758.0, -204586.0),
    (0, 1, -1, 0, -40923.0, -129620.0),
    (1, 0, 0, 0, -34720.0, 108743.0),
    (0, 1, 1, 0, -30383.0, 104755.0),
    (2, 0, 0, -2, 15327.0, 10321.0),
    (0, 0, 1, 2, -12528.0, 0.0),
    (0, 0, 1, -2, 10980.0, 79661.0),
    (4, 0, -1, 0, 10675.0, -34782.0),
    (0, 0, 3, 0, 10034.0, -23210.0),
    (4, 0, -2, 0, 8548.0, -21636.0),
    (2, 1, -1, 0, -7888.0, 24208.0),
    (2, 1, 0, 0, -6766.0, 30824.0),
    (1, 0, -1, 0, -5163.0, -8379.0),
    (1, 1, 0, 0, 4987.0, -16675.0),
    (2, -1, 1, 0, 4036.0, -12831.0),
    (2, 0, 2, 0, 3994.0, -10445.0),
    (4, 0, 0, 0, 3861.0, -11650.0),
    (2, 0, -3, 0, 3665.0, 14403.0),
    (0, 1, -2, 0, -2689.0, -7003.0),
    (2, 0, -1, 2, -2602.0, 0.0),
    (2, -1, -2, 0, 2390.0, 10056.0),
    (1, 0, 1, 0, -2348.0, 6322.0),
    (2, -2, 0, 0, 2236.0, -9884.0),
    (0, 1, 2, 0, -2120.0, 5751.0),
    (0, 2, 0, 0, -2069.0, 0.0),
    (2, -2, -1, 0, 2048.0, -4950.0),
    (2, 0, 1, -2, -1773.0, 4130.0),
    (2, 0, 0, 2, -1595.0, 0.0),
    (4, -1, -1, 0, 1215.0, -3958.0),
    (0, 0, 2, 2, -1110.0, 0.0),
    (3, 0, -1, 0, -892.0, 3258.0),
    (2, 1, 1, 0, -810.0, 2616.0),
    (4, -1, -2, 0, 759.0, -1897.0),
    (0, 2, -1, 0, -713.0, -2117.0),
    (2, 2, -1, 0, -700.0, 2354.0),
    (2, 1, -2, 0, 691.0, 0.0),
    (2, -1, 0, -2, 596.0, 0.0),
    (4, 0, 1, 0, 549.0, -1423.0),
    (0, 0, 4, 0, 537.0, -1117.0),
    (4, -1, 0, 0, 520.0, -1571.0),
    (1, 0, -2, 0, -487.0, -1739.0),
    (2, 1, 0, -2, -399.0, 0.0),
    (0, 0, 2, -2, -381.0, -4421.0),
    (1, 1, 1, 0, 351.0, 0.0),
    (3, 0, -2, 0, -340.0, 0.0),
    (4, 0, -3, 0, 330.0, 0.0),
    (2, -1, 2, 0, 327.0, 0.0),
    (0, 2, 1, 0, -323.0, 1165.0),
    (1, 1, -1, 0, 299.0, 0.0),
    (2, 0, 3, 0, 294.0, 0.0),
    (2, 0, -1, -2, 0.0, 8752.0),
];

/// Latitude terms: multipliers of (D, M, M', F), sum-b coefficient (1e-6 deg). Truncated
/// below 800e-6 deg (~3 arcsec).
const MOON_B: [(i8, i8, i8, i8, f64); 30] = [
    (0, 0, 0, 1, 5128122.0),
    (0, 0, 1, 1, 280602.0),
    (0, 0, 1, -1, 277693.0),
    (2, 0, 0, -1, 173237.0),
    (2, 0, -1, 1, 55413.0),
    (2, 0, -1, -1, 46271.0),
    (2, 0, 0, 1, 32573.0),
    (0, 0, 2, 1, 17198.0),
    (2, 0, 1, -1, 9266.0),
    (0, 0, 2, -1, 8822.0),
    (2, -1, 0, -1, 8216.0),
    (2, 0, -2, -1, 4324.0),
    (2, 0, 1, 1, 4200.0),
    (2, 1, 0, -1, -3359.0),
    (2, -1, -1, 1, 2463.0),
    (2, -1, 0, 1, 2211.0),
    (2, -1, -1, -1, 2065.0),
    (0, 1, -1, -1, -1870.0),
    (4, 0, -1, -1, 1828.0),
    (0, 1, 0, 1, -1794.0),
    (0, 0, 0, 3, -1749.0),
    (0, 1, -1, 1, -1565.0),
    (1, 0, 0, 1, -1491.0),
    (0, 1, 1, 1, -1475.0),
    (0, 1, 1, -1, -1410.0),
    (0, 1, 0, -1, -1344.0),
    (1, 0, 0, -1, -1335.0),
    (0, 0, 3, 1, 1107.0),
    (4, 0, 0, -1, 1021.0),
    (4, 0, -1, 1, 833.0),
];

/// Value and derivative (per Julian century) of a polynomial in `t` with coefficients in degrees.
fn poly_deg(c: &[f64], t: f64) -> (f64, f64) {
    let mut v = 0.0;
    let mut d = 0.0;
    for &ck in c.iter().rev() {
        d = d * t + v;
        v = v * t + ck;
    }
    (v, d)
}

/// Geocentric ecliptic-of-date spherical Moon coordinates and their derivatives:
/// `(lambda_rad, beta_rad, dist_km, dlambda/dT, dbeta/dT, ddist/dT)` with `T` in Julian
/// centuries (TDB) since J2000.
pub(crate) fn moon_spherical_of_date(t: f64) -> (f64, f64, f64, f64, f64, f64) {
    // Fundamental arguments (degrees) as polynomials in T.
    let (lp, lp_d) = poly_deg(
        &[
            218.3164477,
            481267.88123421,
            -0.0015786,
            1.0 / 538841.0,
            -1.0 / 65194000.0,
        ],
        t,
    );
    let (d, d_d) = poly_deg(
        &[
            297.8501921,
            445267.1114034,
            -0.0018819,
            1.0 / 545868.0,
            -1.0 / 113065000.0,
        ],
        t,
    );
    let (m, m_d) = poly_deg(
        &[357.5291092, 35999.0502909, -0.0001536, 1.0 / 24490000.0],
        t,
    );
    let (mp, mp_d) = poly_deg(
        &[
            134.9633964,
            477198.8675055,
            0.0087414,
            1.0 / 69699.0,
            -1.0 / 14712000.0,
        ],
        t,
    );
    let (f, f_d) = poly_deg(
        &[
            93.2720950,
            483202.0175233,
            -0.0036539,
            -1.0 / 3526000.0,
            1.0 / 863310000.0,
        ],
        t,
    );
    let (ecc, ecc_d) = poly_deg(&[1.0, -0.002516, -0.0000074], t);

    // Accumulate sum and its T-derivative of coef * E^|m| * sin/cos(arg).
    let mut sl = 0.0;
    let mut sl_d = 0.0;
    let mut sr = 0.0;
    let mut sr_d = 0.0;
    let mut sb = 0.0;
    let mut sb_d = 0.0;
    let arg = |cd: i8, cm: i8, cmp: i8, cf: i8| -> (f64, f64, f64, f64) {
        let a = (cd as f64 * d + cm as f64 * m + cmp as f64 * mp + cf as f64 * f) * DEG_TO_RAD;
        let a_d =
            (cd as f64 * d_d + cm as f64 * m_d + cmp as f64 * mp_d + cf as f64 * f_d) * DEG_TO_RAD;
        let k = cm.unsigned_abs() as i32;
        let (w, w_d) = match k {
            0 => (1.0, 0.0),
            1 => (ecc, ecc_d),
            _ => (ecc * ecc, 2.0 * ecc * ecc_d),
        };
        (a, a_d, w, w_d)
    };
    for &(cd, cm, cmp, cf, cl, cr) in MOON_LR.iter() {
        let (a, a_d, w, w_d) = arg(cd, cm, cmp, cf);
        let (sa, ca) = a.sin_cos();
        sl += cl * w * sa;
        sl_d += cl * (w_d * sa + w * ca * a_d);
        sr += cr * w * ca;
        sr_d += cr * (w_d * ca - w * sa * a_d);
    }
    for &(cd, cm, cmp, cf, cb) in MOON_B.iter() {
        let (a, a_d, w, w_d) = arg(cd, cm, cmp, cf);
        let (sa, ca) = a.sin_cos();
        sb += cb * w * sa;
        sb_d += cb * (w_d * sa + w * ca * a_d);
    }
    // Additive terms (Venus, Jupiter, flattening of the Earth).
    let a1 = 119.75 + 131.849 * t;
    let a2 = 53.09 + 479264.290 * t;
    let a3 = 313.45 + 481266.484 * t;
    let add = |sum: &mut f64, sum_d: &mut f64, coef: f64, x: f64, x_d: f64| {
        let (s, c) = (x * DEG_TO_RAD).sin_cos();
        *sum += coef * s;
        *sum_d += coef * c * x_d * DEG_TO_RAD;
    };
    add(&mut sl, &mut sl_d, 3958.0, a1, 131.849);
    add(&mut sl, &mut sl_d, 1962.0, lp - f, lp_d - f_d);
    add(&mut sl, &mut sl_d, 318.0, a2, 479264.290);
    add(&mut sb, &mut sb_d, -2235.0, lp, lp_d);
    add(&mut sb, &mut sb_d, 382.0, a3, 481266.484);
    add(&mut sb, &mut sb_d, 175.0, a1 - f, 131.849 - f_d);
    add(&mut sb, &mut sb_d, 175.0, a1 + f, 131.849 + f_d);
    add(&mut sb, &mut sb_d, 127.0, lp - mp, lp_d - mp_d);
    add(&mut sb, &mut sb_d, -115.0, lp + mp, lp_d + mp_d);

    let lambda = (lp + sl * 1e-6) * DEG_TO_RAD;
    let lambda_d = (lp_d + sl_d * 1e-6) * DEG_TO_RAD;
    let beta = sb * 1e-6 * DEG_TO_RAD;
    let beta_d = sb_d * 1e-6 * DEG_TO_RAD;
    let dist = 385000.56 + sr / 1000.0;
    let dist_d = sr_d / 1000.0;
    (lambda, beta, dist, lambda_d, beta_d, dist_d)
}

/// Geocentric position (AU) and velocity (AU/day) of the Moon in the J2000 `frame`
/// (truncated ELP-2000/82; typical accuracy ~10 arcsec and a few km in distance).
pub fn moon_geocentric(epoch: Epoch, frame: Frame) -> (Vec3, Vec3) {
    let mjd = epoch.mjd_tdb();
    let t = (mjd - MJD_J2000) / JULIAN_CENTURY_DAYS;
    let (lam, bet, dist, lam_d, bet_d, dist_d) = moon_spherical_of_date(t);
    let (sl, cl) = lam.sin_cos();
    let (sb, cb) = bet.sin_cos();
    let u = Vec3::new(cb * cl, cb * sl, sb);
    let e_lam = Vec3::new(-sl, cl, 0.0);
    let e_bet = Vec3::new(-sb * cl, -sb * sl, cb);
    let r_km = u * dist;
    // per century -> per day
    let v_km_day =
        (u * dist_d + (e_lam * (cb * lam_d) + e_bet * bet_d) * dist) / JULIAN_CENTURY_DAYS;

    // Ecliptic of date -> mean equator of date -> mean equator J2000.
    let eps = mean_obliquity_iau2006(epoch.mjd_tt());
    let rot: Mat3 = precession_matrix_iau2006(epoch.mjd_tt())
        .transpose()
        .mul_mat(Mat3::rot_x(-eps));
    let r_eq = rot.mul_vec(r_km) / AU_KM;
    let v_eq = rot.mul_vec(v_km_day) / AU_KM;
    (
        Frame::rotate_vec3(r_eq, Frame::Equatorial, frame),
        Frame::rotate_vec3(v_eq, Frame::Equatorial, frame),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use statorb_core::constants::DAY_SEC;
    use statorb_core::TimeScale;

    const KM_S_PER_AU_DAY: f64 = AU_KM / DAY_SEC;

    #[test]
    fn kepler_solver_round_trip() {
        for &e in &[0.0, 0.01, 0.3, 0.7, 0.95, 0.999] {
            for k in 0..37 {
                let m = -PI + k as f64 * (TWO_PI / 36.0);
                let ea = solve_kepler(m, e).unwrap();
                let back = ea - e * ea.sin();
                assert!(
                    ((back - m + PI).rem_euclid(TWO_PI) - PI).abs() < 1e-13,
                    "e={e} m={m}"
                );
            }
        }
    }

    #[test]
    fn earth_sun_distance_and_speed() {
        let eph = AnalyticalEphemeris::new();
        let mut speed_sum = 0.0;
        let n = 365;
        for k in 0..n {
            let ep = Epoch::J2000.add_days(k as f64);
            let s = eph
                .body_state_heliocentric(Body::Earth, ep, Frame::Ecliptic)
                .unwrap();
            let r = s.pos().norm();
            assert!((0.98..1.02).contains(&r), "r = {r}");
            let v = s.vel().norm() * KM_S_PER_AU_DAY;
            assert!((29.2..30.4).contains(&v), "v = {v} km/s");
            speed_sum += v;
        }
        let mean = speed_sum / n as f64;
        assert!((mean - 29.78).abs() < 0.03, "mean speed {mean}");
    }

    #[test]
    fn earth_matches_de_at_j2000() {
        // JPL Horizons/DE: Earth heliocentric ecliptic J2000 at 2000-01-01 12:00 TDB.
        let eph = AnalyticalEphemeris::new();
        let ep = Epoch::from_mjd(MJD_J2000, TimeScale::Tdb);
        let s = eph
            .body_state_heliocentric(Body::Earth, ep, Frame::Ecliptic)
            .unwrap();
        let r_ref = Vec3::new(
            -1.771350992727098e-1,
            9.672416867665306e-1,
            -4.085281582511366e-6,
        );
        let v_ref = Vec3::new(
            -1.720762506872895e-2,
            -3.158782144324866e-3,
            1.049888594613343e-7,
        );
        assert!(
            (s.pos() - r_ref).norm() < 2e-4,
            "dr = {}",
            (s.pos() - r_ref).norm()
        );
        assert!(
            (s.vel() - v_ref).norm() < 5e-6,
            "dv = {}",
            (s.vel() - v_ref).norm()
        );
    }

    #[test]
    fn analytic_velocity_matches_finite_difference() {
        let eph = AnalyticalEphemeris::new();
        let bodies = [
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
        let ep = Epoch::from_mjd(60_000.25, TimeScale::Tt);
        let h = 1e-3;
        for frame in [Frame::Ecliptic, Frame::Equatorial] {
            for &b in &bodies {
                let s = eph.body_state_heliocentric(b, ep, frame).unwrap();
                let p1 = eph
                    .body_state_heliocentric(b, ep.add_days(h), frame)
                    .unwrap()
                    .pos();
                let p0 = eph
                    .body_state_heliocentric(b, ep.add_days(-h), frame)
                    .unwrap()
                    .pos();
                let fd = (p1 - p0) / (2.0 * h);
                let err = (fd - s.vel()).norm() / s.vel().norm();
                // Moon: rotation of the of-date frame is neglected (~1e-7).
                assert!(err < 2e-7, "{b:?} {frame:?}: rel err {err}");
            }
        }
        // Table 2 including the b,c,s,f terms (year ~ 1500 AD).
        let eph2 = AnalyticalEphemeris::with_table(StandishTable::Years3000BcTo3000Ad);
        let ep = Epoch::from_mjd(MJD_J2000 - 500.0 * 365.25, TimeScale::Tt);
        // Larger step: at MJD ~ -1.3e5 the epoch itself is quantised to ~3e-11 day.
        let h = 0.1;
        for &b in &[
            Body::Jupiter,
            Body::Saturn,
            Body::Uranus,
            Body::Neptune,
            Body::Pluto,
        ] {
            let s = eph2
                .body_state_heliocentric(b, ep, Frame::Ecliptic)
                .unwrap();
            let p1 = eph2
                .body_state_heliocentric(b, ep.add_days(h), Frame::Ecliptic)
                .unwrap()
                .pos();
            let p0 = eph2
                .body_state_heliocentric(b, ep.add_days(-h), Frame::Ecliptic)
                .unwrap()
                .pos();
            let fd = (p1 - p0) / (2.0 * h);
            let err = (fd - s.vel()).norm() / s.vel().norm();
            assert!(err < 1e-8, "{b:?}: {err}");
        }
    }

    #[test]
    fn frames_are_consistent_rotations() {
        let eph = AnalyticalEphemeris::new();
        let ep = Epoch::from_mjd(59_000.0, TimeScale::Tt);
        let ecl = eph
            .body_state_heliocentric(Body::Mars, ep, Frame::Ecliptic)
            .unwrap();
        let eq = eph
            .body_state_heliocentric(Body::Mars, ep, Frame::Equatorial)
            .unwrap();
        let back = Frame::rotate_vec3(eq.pos(), Frame::Equatorial, Frame::Ecliptic);
        assert!((back - ecl.pos()).norm() < 1e-15);
        assert!((ecl.pos().norm() - eq.pos().norm()).abs() < 1e-15);
    }

    #[test]
    fn moon_matches_meeus_example() {
        // Meeus, Astronomical Algorithms, example 47.a: 1992 April 12, 0h TD (JD 2448724.5).
        let t = (2448724.5 - 2451545.0) / 36525.0;
        let (lam, bet, dist, ..) = moon_spherical_of_date(t);
        let lam_deg = lam.to_degrees().rem_euclid(360.0);
        assert!((lam_deg - 133.162655).abs() < 2e-3, "lambda {lam_deg}");
        assert!(
            (bet.to_degrees() - (-3.229126)).abs() < 2e-3,
            "beta {}",
            bet.to_degrees()
        );
        assert!((dist - 368409.7).abs() < 1.0, "dist {dist}");
    }

    #[test]
    fn earth_moon_split_preserves_barycenter() {
        let eph = AnalyticalEphemeris::new();
        let ep = Epoch::from_mjd(59_500.0, TimeScale::Tt);
        let f = Frame::Equatorial;
        let e = eph.body_state_heliocentric(Body::Earth, ep, f).unwrap();
        let m = eph.body_state_heliocentric(Body::Moon, ep, f).unwrap();
        let b = eph
            .body_state_heliocentric(Body::EarthMoonBarycenter, ep, f)
            .unwrap();
        let bary = (e.pos() * GM_EARTH + m.pos() * GM_MOON) / (GM_EARTH + GM_MOON);
        assert!((bary - b.pos()).norm() < 1e-14);
        let em_km = (m.pos() - e.pos()).norm() * AU_KM;
        assert!((356_000.0..407_000.0).contains(&em_km), "{em_km}");
    }

    #[test]
    fn sun_barycentric_offset_is_reasonable() {
        let eph = AnalyticalEphemeris::new();
        let ep = Epoch::from_mjd(60_000.0, TimeScale::Tt);
        let s = eph.sun_state_barycentric(ep, Frame::Equatorial).unwrap();
        let r = s.pos().norm();
        // The Sun wanders within ~2 solar radii (~0.01 AU) of the barycenter at ~10-15 m/s.
        assert!(r > 1e-4 && r < 0.012, "{r}");
        let v_m_s = s.vel().norm() * AU_KM * 1000.0 / DAY_SEC;
        assert!(v_m_s > 1.0 && v_m_s < 20.0, "{v_m_s}");
        let helio = eph
            .body_state_heliocentric(Body::Sun, ep, Frame::Equatorial)
            .unwrap();
        assert_eq!(helio, Vec6::ZERO);
    }

    #[test]
    fn out_of_range_is_an_error() {
        let eph = AnalyticalEphemeris::with_table(StandishTable::Years1800To2050);
        let ep = Epoch::from_mjd(MJD_J2000 + 100.0 * 365.25, TimeScale::Tt);
        assert!(eph
            .body_state_heliocentric(Body::Mars, ep, Frame::Ecliptic)
            .is_err());
        assert!(AnalyticalEphemeris::new()
            .body_state_heliocentric(Body::Mars, ep, Frame::Ecliptic)
            .is_ok());
        let far = Epoch::from_mjd(MJD_J2000 + 2000.0 * 365.25, TimeScale::Tt);
        assert!(AnalyticalEphemeris::new()
            .body_state_heliocentric(Body::Mars, far, Frame::Ecliptic)
            .is_err());
    }
}
