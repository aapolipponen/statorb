//! Gragg-Bulirsch-Stoer extrapolation integrator for first-order systems.
//!
//! Each macro step `H` is integrated with Gragg's modified midpoint rule (Gragg 1965) for
//! the even substep counts of the Deuflhard sequence `n_k = 2, 4, 6, ..., 16`. The midpoint
//! results have an asymptotic error expansion in even powers of `h = H / n_k`, so the
//! sequence is extrapolated to `h -> 0` with the Aitken-Neville polynomial scheme in `h^2`
//! (Bulirsch & Stoer 1966; Deuflhard 1983; Hairer, Norsett & Wanner, *Solving ODEs I*,
//! sect. II.9). The step is accepted once two successive diagonal entries agree to the
//! requested relative tolerance; the next step size follows from the error estimate
//! `H_new = H * 0.94 (0.65 / err)^(1/(2k+1))`.
//!
//! The 6D state `(r, v)` or the 42D state `(r, v, Phi)` (variational equations
//! `Phi' = [[0, I], [da/dr, da/dv]] Phi`) are integrated as increments over each macro step
//! and accumulated with compensated summation.

use statorb_core::{CartesianElements, Epoch, Mat6, Result, StatOrbError, Vec3};

use crate::{ForceModel, Propagator};

/// Deuflhard step-number sequence.
pub const STEP_SEQUENCE: [usize; 8] = [2, 4, 6, 8, 10, 12, 14, 16];

#[derive(Debug, Clone, Copy)]
pub(crate) struct BsSettings {
    pub rtol: f64,
    pub initial_dt: Option<f64>,
    pub max_steps: usize,
}

/// Scaled max-norm of `d` over 3-vector blocks: each block is measured relative to the
/// largest norm of that block among `refs`.
fn block_error(d: &[f64], refs: &[&[f64]], rtol: f64) -> f64 {
    let mut worst: f64 = 0.0;
    for blk in 0..d.len() / 3 {
        let r = 3 * blk..3 * blk + 3;
        let dn = d[r.clone()].iter().map(|x| x * x).sum::<f64>().sqrt();
        let mut sc: f64 = 0.0;
        for y in refs {
            sc = sc.max(y[r.clone()].iter().map(|x| x * x).sum::<f64>().sqrt());
        }
        if dn == 0.0 {
            continue;
        }
        worst = worst.max(dn / (rtol * sc.max(1e-300)));
    }
    worst
}

/// Integrate `y' = deriv(t, y)` from `t = 0` to `t = t_end` in place.
pub(crate) fn bs_integrate<F>(
    settings: &BsSettings,
    t_end: f64,
    y: &mut [f64],
    mut deriv: F,
) -> Result<()>
where
    F: FnMut(f64, &[f64], &mut [f64]) -> Result<()>,
{
    let n = y.len();
    if !n.is_multiple_of(3) {
        return Err(StatOrbError::InvalidArgument(
            "bulirsch-stoer: dimension must be a multiple of 3".into(),
        ));
    }
    if t_end == 0.0 {
        return Ok(());
    }
    if !t_end.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "bulirsch-stoer: non-finite time span".into(),
        ));
    }
    let dir = t_end.signum();
    let kmax = STEP_SEQUENCE.len();
    let mut yc = vec![0.0; n];
    let mut y0 = vec![0.0; n];
    let mut f0 = vec![0.0; n];
    let mut ytmp = vec![0.0; n];
    let mut ftmp = vec![0.0; n];
    let mut zprev = vec![0.0; n];
    let mut zcur = vec![0.0; n];
    let mut table: Vec<Vec<Vec<f64>>> = (0..kmax)
        .map(|k| (0..=k).map(|_| vec![0.0; n]).collect())
        .collect();
    let mut diff = vec![0.0; n];

    let mut t = 0.0f64;
    let mut tc = 0.0f64;
    let mut hstep = match settings.initial_dt {
        Some(d) if d != 0.0 => d.abs(),
        _ => {
            // Characteristic time |r| / |v| of the leading position/velocity blocks.
            let rn = y[..3].iter().map(|x| x * x).sum::<f64>().sqrt();
            let vn = y[3.min(n - 3)..3.min(n - 3) + 3]
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            if rn > 0.0 && vn > 0.0 {
                0.05 * rn / vn
            } else {
                0.01 * t_end.abs()
            }
        }
    } * dir;

    let mut steps = 0usize;
    let mut rejections = 0usize;
    loop {
        let remaining = (t_end - t) - tc;
        let mut last = false;
        if hstep.abs() >= remaining.abs() * (1.0 - 1e-14) {
            hstep = remaining;
            last = true;
        }
        for i in 0..n {
            y0[i] = y[i] + yc[i];
        }
        deriv(t, &y0, &mut f0)?;
        let mut accepted: Option<(usize, f64)> = None;
        let mut last_err = f64::INFINITY;
        for k in 0..kmax {
            let m = STEP_SEQUENCE[k];
            let h = hstep / m as f64;
            // Gragg modified midpoint on increments z relative to y0.
            for i in 0..n {
                zprev[i] = 0.0;
                zcur[i] = h * f0[i];
            }
            for s in 1..m {
                for i in 0..n {
                    ytmp[i] = y[i] + (yc[i] + zcur[i]);
                }
                deriv(t + s as f64 * h, &ytmp, &mut ftmp)?;
                for i in 0..n {
                    let znext = zprev[i] + 2.0 * h * ftmp[i];
                    zprev[i] = zcur[i];
                    zcur[i] = znext;
                }
            }
            for i in 0..n {
                ytmp[i] = y[i] + (yc[i] + zcur[i]);
            }
            deriv(t + hstep, &ytmp, &mut ftmp)?;
            {
                let row = &mut table[k][0];
                for i in 0..n {
                    row[i] = 0.5 * (zcur[i] + zprev[i] + h * ftmp[i]);
                }
            }
            // Aitken-Neville extrapolation in h^2.
            for j in 1..=k {
                let ratio = (STEP_SEQUENCE[k] as f64 / STEP_SEQUENCE[k - j] as f64).powi(2);
                let (prev_rows, cur_rows) = table.split_at_mut(k);
                let prev = &prev_rows[k - 1][j - 1];
                let cur = &mut cur_rows[0];
                let (left, right) = cur.split_at_mut(j);
                let tjm1 = &left[j - 1];
                let tj = &mut right[0];
                for i in 0..n {
                    tj[i] = tjm1[i] + (tjm1[i] - prev[i]) / (ratio - 1.0);
                }
            }
            if k >= 1 {
                for i in 0..n {
                    diff[i] = table[k][k][i] - table[k][k - 1][i];
                    ytmp[i] = y0[i] + table[k][k][i];
                }
                let err = block_error(&diff, &[&y0, &ytmp], settings.rtol);
                if !err.is_finite() {
                    break;
                }
                last_err = err;
                if k >= 2 && err <= 1.0 {
                    accepted = Some((k, err));
                    break;
                }
            }
        }
        match accepted {
            None => {
                rejections += 1;
                if rejections > 10_000 {
                    return Err(StatOrbError::ConvergenceFailure(
                        "bulirsch-stoer: too many rejections".into(),
                    ));
                }
                let fac = if last_err.is_finite() {
                    (0.94 * (0.65 / last_err).powf(1.0 / (2 * kmax - 1) as f64)).clamp(0.1, 0.5)
                } else {
                    0.25
                };
                hstep *= fac;
                if hstep.abs() < 1e-14 * t_end.abs().max(1.0) {
                    return Err(StatOrbError::ConvergenceFailure(
                        "bulirsch-stoer: step size underflow".into(),
                    ));
                }
                continue;
            }
            Some((k, err)) => {
                let inc = &table[k][k];
                for i in 0..n {
                    let yi = &mut y[i];
                    let ci = &mut yc[i];
                    let yv = inc[i] + *ci;
                    let tt = *yi + yv;
                    *ci = yv - (tt - *yi);
                    *yi = tt;
                }
                {
                    let yv = hstep + tc;
                    let tt = t + yv;
                    tc = yv - (tt - t);
                    t = tt;
                }
                steps += 1;
                if last {
                    break;
                }
                if steps > settings.max_steps {
                    return Err(StatOrbError::ConvergenceFailure(
                        "bulirsch-stoer: too many steps".into(),
                    ));
                }
                let mut fac = if err > 0.0 {
                    0.94 * (0.65 / err).powf(1.0 / (2 * k + 1) as f64)
                } else {
                    4.0
                };
                fac = fac.clamp(0.2, 4.0);
                // Aim for convergence in the middle of the sequence.
                if k >= kmax - 1 {
                    fac = fac.min(0.7);
                } else if k <= 3 {
                    fac = fac.max(1.3);
                }
                hstep *= fac;
            }
        }
    }
    for i in 0..n {
        y[i] += yc[i];
    }
    Ok(())
}

/// Bulirsch-Stoer propagator with optional variational equations (42D state).
#[derive(Clone, Copy)]
pub struct BulirschStoer<'a> {
    pub force: &'a dyn ForceModel,
    /// Relative per-step tolerance (default `1e-13`).
    pub rtol: f64,
    pub initial_dt: Option<f64>,
    pub max_steps: usize,
}

impl<'a> BulirschStoer<'a> {
    pub fn new(force: &'a dyn ForceModel) -> Self {
        Self {
            force,
            rtol: 1e-13,
            initial_dt: None,
            max_steps: 10_000_000,
        }
    }

    pub fn with_tolerance(mut self, rtol: f64) -> Self {
        self.rtol = rtol;
        self
    }

    pub fn with_initial_dt(mut self, dt: f64) -> Self {
        self.initial_dt = Some(dt);
        self
    }

    fn run(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
        stm: bool,
    ) -> Result<(CartesianElements, Mat6)> {
        let n = if stm { 42 } else { 6 };
        let mut y = vec![0.0; n];
        y[..3].copy_from_slice(&state.pos.0);
        y[3..6].copy_from_slice(&state.vel.0);
        if stm {
            // Column c occupies y[6 + 6c .. 6 + 6c + 6] = (dr/dx0_c, dv/dx0_c).
            for c in 0..6 {
                y[6 + 6 * c + c] = 1.0;
            }
        }
        let force = self.force;
        let settings = BsSettings {
            rtol: self.rtol,
            initial_dt: self.initial_dt,
            max_steps: self.max_steps,
        };
        bs_integrate(&settings, to.sub_days(from), &mut y, |t, ys, dy| {
            let epoch = from.add_days(t);
            let r = Vec3::new(ys[0], ys[1], ys[2]);
            let v = Vec3::new(ys[3], ys[4], ys[5]);
            dy[..3].copy_from_slice(&ys[3..6]);
            if !stm {
                dy[3..6].copy_from_slice(&force.acceleration(epoch, r, v)?.0);
                return Ok(());
            }
            let (a, dr, dv) = force.acceleration_and_partials(epoch, r, v)?;
            dy[3..6].copy_from_slice(&a.0);
            for c in 0..6 {
                let o = 6 + 6 * c;
                for i in 0..3 {
                    dy[o + i] = ys[o + 3 + i];
                    dy[o + 3 + i] = dr[i][0] * ys[o]
                        + dr[i][1] * ys[o + 1]
                        + dr[i][2] * ys[o + 2]
                        + dv[i][0] * ys[o + 3]
                        + dv[i][1] * ys[o + 4]
                        + dv[i][2] * ys[o + 5];
                }
            }
            Ok(())
        })?;
        let mut phi = Mat6::IDENTITY;
        if stm {
            for c in 0..6 {
                for i in 0..6 {
                    phi.0[i][c] = y[6 + 6 * c + i];
                }
            }
        }
        Ok((
            CartesianElements::new(
                Vec3::new(y[0], y[1], y[2]),
                Vec3::new(y[3], y[4], y[5]),
                state.frame,
            ),
            phi,
        ))
    }
}

impl Propagator for BulirschStoer<'_> {
    fn propagate_state(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<CartesianElements> {
        Ok(self.run(state, from, to, false)?.0)
    }

    fn propagate_with_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<(CartesianElements, Mat6)> {
        self.run(state, from, to, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn harmonic_oscillator_forward_and_backward() {
        // x'' = -x as a first-order system padded to 3-vector blocks.
        let settings = BsSettings {
            rtol: 1e-13,
            initial_dt: None,
            max_steps: 100_000,
        };
        for &t_end in &[20.0 * std::f64::consts::PI + 0.3, -7.5] {
            let mut y = vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
            bs_integrate(&settings, t_end, &mut y, |_, ys, dy| {
                dy[..3].copy_from_slice(&ys[3..6]);
                for i in 0..3 {
                    dy[3 + i] = -ys[i];
                }
                Ok(())
            })
            .unwrap();
            let (s, c) = f64::sin_cos(t_end);
            assert!((y[0] - c).abs() < 1e-12, "{:e}", y[0] - c);
            assert!((y[1] - s).abs() < 1e-12, "{:e}", y[1] - s);
            assert!((y[3] + s).abs() < 1e-12);
            assert!((y[4] - c).abs() < 1e-12);
        }
    }

    #[test]
    fn rejects_bad_dimension() {
        let settings = BsSettings {
            rtol: 1e-12,
            initial_dt: None,
            max_steps: 10,
        };
        let mut y = vec![1.0, 2.0];
        assert!(bs_integrate(&settings, 1.0, &mut y, |_, _, _| Ok(())).is_err());
    }
}
