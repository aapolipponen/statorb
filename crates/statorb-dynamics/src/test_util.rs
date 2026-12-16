//! Shared helpers for unit tests (compiled only under `cfg(test)`).

use statorb_core::{Epoch, Frame, Mat6, Result, StatOrbError, Vec3, Vec6};
use statorb_ephem::{Body, PlanetaryEphemeris};

/// Plain 6-array state helper.
pub struct Vec6Arr(pub [f64; 6]);

impl Vec6Arr {
    pub fn from_rv(r: Vec3, v: Vec3) -> Self {
        Self([r.0[0], r.0[1], r.0[2], v.0[0], v.0[1], v.0[2]])
    }
}

/// Heliocentric state at perihelion of a conic with perihelion distance `q`, eccentricity `e`,
/// rotated by inclination `inc`, node `node`, argument of perihelion `argp`.
pub fn perihelion_state(mu: f64, q: f64, e: f64, inc: f64, node: f64, argp: f64) -> (Vec3, Vec3) {
    let vq = (mu * (1.0 + e) / q).sqrt();
    let (si, ci) = inc.sin_cos();
    let (so, co) = node.sin_cos();
    let (sw, cw) = argp.sin_cos();
    let p = Vec3::new(co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si);
    let qv = Vec3::new(-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si);
    (q * p, vq * qv)
}

/// 5-point central finite-difference Jacobian of a 6 -> 6 map.
/// Step for variable `j` is `rel_step * scales[j]`.
pub fn fd_jacobian6(
    x0: &[f64; 6],
    scales: &[f64; 6],
    rel_step: f64,
    mut f: impl FnMut(&[f64; 6]) -> [f64; 6],
) -> Mat6 {
    let mut jac = [[0.0; 6]; 6];
    for j in 0..6 {
        let h = rel_step * scales[j];
        let mut eval = |s: f64| {
            let mut x = *x0;
            x[j] += s * h;
            f(&x)
        };
        let p1 = eval(1.0);
        let m1 = eval(-1.0);
        let p2 = eval(2.0);
        let m2 = eval(-2.0);
        for i in 0..6 {
            jac[i][j] = (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * h);
        }
    }
    Mat6(jac)
}

/// Largest error over the four 3x3 blocks, each measured relative to the largest
/// magnitude entry of the reference block (blocks carry different physical units).
pub fn block_rel_err(a: &Mat6, reference: &Mat6) -> f64 {
    let mut worst: f64 = 0.0;
    for bi in 0..2 {
        for bj in 0..2 {
            let mut scale: f64 = 0.0;
            let mut err: f64 = 0.0;
            for i in 0..3 {
                for j in 0..3 {
                    let (ii, jj) = (3 * bi + i, 3 * bj + j);
                    scale = scale.max(reference.0[ii][jj].abs());
                    err = err.max((a.0[ii][jj] - reference.0[ii][jj]).abs());
                }
            }
            worst = worst.max(err / scale.max(1e-300));
        }
    }
    worst
}

/// max |Phi^T J Phi - J| with J = [[0, I], [-I, 0]].
pub fn symplectic_defect(phi: &Mat6) -> f64 {
    let mut j = [[0.0; 6]; 6];
    for i in 0..3 {
        j[i][i + 3] = 1.0;
        j[i + 3][i] = -1.0;
    }
    let jm = Mat6(j);
    let prod = phi.transpose().mul_mat(jm).mul_mat(*phi);
    let mut worst: f64 = 0.0;
    for a in 0..6 {
        for b in 0..6 {
            worst = worst.max((prod.0[a][b] - j[a][b]).abs());
        }
    }
    worst
}

/// Mock ephemeris: listed bodies on circular, coplanar heliocentric orbits.
pub struct CircularEphemeris {
    /// (body, radius AU, phase at J2000 rad)
    pub bodies: Vec<(Body, f64, f64)>,
    pub mu: f64,
}

impl CircularEphemeris {
    pub fn jupiter() -> Self {
        Self {
            bodies: vec![(Body::Jupiter, 5.2, 0.4)],
            mu: statorb_core::constants::GM_SUN,
        }
    }
}

impl PlanetaryEphemeris for CircularEphemeris {
    fn body_state_heliocentric(&self, body: Body, epoch: Epoch, _frame: Frame) -> Result<Vec6> {
        let (_, a, ph) = self
            .bodies
            .iter()
            .find(|(b, _, _)| *b == body)
            .copied()
            .ok_or_else(|| StatOrbError::Ephemeris(format!("mock ephemeris has no {body:?}")))?;
        let n = (self.mu / (a * a * a)).sqrt();
        let t = epoch.sub_days(Epoch::J2000);
        let th = ph + n * t;
        let (s, c) = th.sin_cos();
        Ok(Vec6::new([a * c, a * s, 0.0, -a * n * s, a * n * c, 0.0]))
    }
}
