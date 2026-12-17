//! IAS15: 15th-order implicit Gauss-Radau integrator for second-order ODEs
//! `r'' = a(t, r, r')`, after Everhart (1985, *Dynamics of Comets*, IAU Coll. 83, p. 185)
//! and Rein & Spiegel (2015, MNRAS 446, 1424).
//!
//! Within a step of length `dt` (`t = t0 + h dt`, `h in [0, 1]`) the acceleration is a
//! degree-7 polynomial `a(h) = a0 + b0 h + b1 h^2 + ... + b6 h^7`, fixed by the values at
//! the 8 Gauss-Radau nodes `h_0 = 0 < h_1 < ... < h_7 < 1` (roots of `P_7 + P_8` mapped to
//! `[0, 1]`). The Newton form `a(h) = a0 + sum_k g_k prod_{i<k} (h - h_i)` gives the `g_k`
//! by divided differences; the `b_k` follow by expanding the Newton basis polynomials.
//! The implicit system is solved by predictor-corrector iteration to roundoff, positions
//! and velocities are accumulated with compensated summation, and the step size is
//! controlled by the size of `b6` relative to the acceleration (Rein & Spiegel 2015,
//! eq. 11). Variational equations for the 6x6 STM are integrated alongside the state as
//! 6 additional second-order 3-vectors.

use statorb_core::{CartesianElements, Epoch, Mat6, Result, StatOrbError, Vec3};
use statorb_ephem::{Body, PlanetaryEphemeris};

use crate::{CloseApproach, ForceModel, Propagator};

/// Gauss-Radau spacings on [0, 1] (roots of P_7(x) + P_8(x), x = 2h - 1, plus h = 0).
pub const RADAU_NODES: [f64; 8] = [
    0.0,
    0.056_262_560_536_922_15,
    0.180_240_691_736_892_36,
    0.352_624_717_113_169_6,
    0.547_153_626_330_555_4,
    0.734_210_177_215_410_5,
    0.885_320_946_839_095_8,
    0.977_520_613_561_287_5,
];

/// `c[k][j]`: coefficient of `h^(j+1)` in `P_{k+1}(h) = prod_{i=0}^{k} (h - h_i)`.
fn newton_to_monomial() -> [[f64; 7]; 7] {
    let mut c = [[0.0; 7]; 7];
    let mut poly = [0.0f64; 9];
    poly[0] = 1.0;
    for k in 0..7 {
        // poly *= (h - H[k])
        let mut next = [0.0f64; 9];
        for p in 0..8 {
            next[p + 1] += poly[p];
            next[p] -= RADAU_NODES[k] * poly[p];
        }
        poly = next;
        c[k][..=k].copy_from_slice(&poly[1..=k + 1]);
    }
    c
}

fn binom(n: usize, k: usize) -> f64 {
    let mut r = 1.0;
    for i in 0..k {
        r = r * (n - i) as f64 / (i + 1) as f64;
    }
    r
}

/// Integrator settings.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Settings {
    pub epsilon: f64,
    pub initial_dt: Option<f64>,
    pub min_dt: f64,
    pub max_steps: usize,
}

/// An accepted step as seen by a step observer (dense output over the step).
pub(crate) struct StepView<'s> {
    pub t0: f64,
    pub dt: f64,
    x0: &'s [f64],
    xc: &'s [f64],
    v0: &'s [f64],
    vc: &'s [f64],
    a0: &'s [f64],
    b: &'s [Vec<f64>; 7],
}

impl StepView<'_> {
    /// Dense-output position and velocity of components `i0..i0+3` at fraction `h`.
    pub fn pos_vel(&self, i0: usize, h: f64) -> (Vec3, Vec3) {
        let mut r = Vec3::ZERO;
        let mut v = Vec3::ZERO;
        for d in 0..3 {
            let i = i0 + d;
            let (dx, dv) = increments(self.dt, h, self.v0[i] + self.vc[i], self.a0[i], self.b, i);
            r.0[d] = self.x0[i] + (self.xc[i] + dx);
            v.0[d] = self.v0[i] + (self.vc[i] + dv);
        }
        (r, v)
    }
}

/// Position and velocity increments from the step start to fraction `h` for component `i`.
#[inline]
fn increments(dt: f64, h: f64, v0: f64, a0: f64, b: &[Vec<f64>; 7], i: usize) -> (f64, f64) {
    let px = ((((((b[6][i] / 72.0 * h + b[5][i] / 56.0) * h + b[4][i] / 42.0) * h
        + b[3][i] / 30.0)
        * h
        + b[2][i] / 20.0)
        * h
        + b[1][i] / 12.0)
        * h
        + b[0][i] / 6.0)
        * h
        + a0 / 2.0;
    let pv = ((((((b[6][i] / 8.0 * h + b[5][i] / 7.0) * h + b[4][i] / 6.0) * h + b[3][i] / 5.0)
        * h
        + b[2][i] / 4.0)
        * h
        + b[1][i] / 3.0)
        * h
        + b[0][i] / 2.0)
        * h
        + a0;
    let dth = dt * h;
    (dth * v0 + dth * dth * px, dth * pv)
}

#[inline]
fn kahan_add(hi: &mut f64, lo: &mut f64, inc: f64) {
    let y = inc + *lo;
    let t = *hi + y;
    *lo = y - (t - *hi);
    *hi = t;
}

/// Integrate `x'' = accel(t, x, x')` from `t = 0` to `t = t_end`.
/// `n_err` leading components (one 3-vector block) drive the step-size control; all 3-vector
/// blocks take part in the predictor-corrector convergence test.
pub(crate) fn integrate<F, O>(
    settings: &Settings,
    t_end: f64,
    x: &mut [f64],
    v: &mut [f64],
    n_err: usize,
    mut accel: F,
    mut observer: O,
) -> Result<()>
where
    F: FnMut(f64, &[f64], &[f64], &mut [f64]) -> Result<()>,
    O: FnMut(&StepView<'_>) -> Result<bool>,
{
    let n = x.len();
    if v.len() != n || !n.is_multiple_of(3) || n_err > n {
        return Err(StatOrbError::InvalidArgument(
            "ias15: inconsistent dimensions".into(),
        ));
    }
    if t_end == 0.0 {
        return Ok(());
    }
    if !t_end.is_finite() {
        return Err(StatOrbError::InvalidArgument(
            "ias15: non-finite time span".into(),
        ));
    }
    let c = newton_to_monomial();
    let h = RADAU_NODES;
    let safety = 0.25;
    let dir = t_end.signum();

    let mut xc = vec![0.0; n];
    let mut vc = vec![0.0; n];
    let mut b: [Vec<f64>; 7] = std::array::from_fn(|_| vec![0.0; n]);
    let mut g: [Vec<f64>; 7] = std::array::from_fn(|_| vec![0.0; n]);
    let mut a: [Vec<f64>; 8] = std::array::from_fn(|_| vec![0.0; n]);
    let mut xs = vec![0.0; n];
    let mut vs = vec![0.0; n];
    let mut b6_old = vec![0.0; n];

    let mut t = 0.0f64;
    let mut tc = 0.0f64;

    // Initial step.
    let mut dt = match settings.initial_dt {
        Some(d) if d != 0.0 => dir * d.abs(),
        _ => {
            xs.copy_from_slice(x);
            vs.copy_from_slice(v);
            accel(0.0, &xs, &vs, &mut a[0])?;
            let rn = x[..n_err.max(1)].iter().map(|q| q * q).sum::<f64>().sqrt();
            let an = a[0][..n_err.max(1)]
                .iter()
                .map(|q| q * q)
                .sum::<f64>()
                .sqrt();
            let guess = if rn > 0.0 && an > 0.0 {
                0.05 * (rn / an).sqrt()
            } else {
                0.01 * t_end.abs()
            };
            dir * guess.min(t_end.abs())
        }
    };

    let mut steps = 0usize;
    let mut rejections = 0usize;
    loop {
        let remaining = (t_end - t) - tc;
        let mut last = false;
        if dt.abs() >= remaining.abs() * (1.0 - 1e-14) {
            let q = remaining / dt;
            scale_b(&mut b, q);
            dt = remaining;
            last = true;
        }
        // Acceleration at step start.
        for i in 0..n {
            xs[i] = x[i] + xc[i];
            vs[i] = v[i] + vc[i];
        }
        accel(t + tc, &xs, &vs, &mut a[0])?;
        // g consistent with the predicted b.
        b_to_g(&c, &b, &mut g);

        let mut prev_err = f64::INFINITY;
        for iter in 0..12 {
            b6_old.copy_from_slice(&b[6]);
            for k in 1..8 {
                let hk = h[k];
                for i in 0..n {
                    let (dx, dv) = increments(dt, hk, v[i] + vc[i], a[0][i], &b, i);
                    xs[i] = x[i] + (xc[i] + dx);
                    vs[i] = v[i] + (vc[i] + dv);
                }
                let (head, tail) = a.split_at_mut(k);
                accel((t + tc) + hk * dt, &xs, &vs, &mut tail[0])?;
                let ak = &tail[0];
                let a0 = &head[0];
                for i in 0..n {
                    // Newton divided difference for g_{k}.
                    let mut gi = (ak[i] - a0[i]) / hk;
                    for m in 1..k {
                        gi = (gi - g[m - 1][i]) / (hk - h[m]);
                    }
                    g[k - 1][i] = gi;
                    for j in 0..k {
                        let mut s = 0.0;
                        for kk in j..7 {
                            s += c[kk][j] * g[kk][i];
                        }
                        b[j][i] = s;
                    }
                }
            }
            // Convergence of the implicit system, block by block.
            let mut err: f64 = 0.0;
            for blk in 0..n / 3 {
                let mut db: f64 = 0.0;
                let mut amax: f64 = 0.0;
                for i in 3 * blk..3 * blk + 3 {
                    db = db.max((b[6][i] - b6_old[i]).abs());
                    for ak in a.iter() {
                        amax = amax.max(ak[i].abs());
                    }
                }
                if amax > 0.0 {
                    err = err.max(db / amax);
                }
            }
            if !err.is_finite() {
                return Err(StatOrbError::ConvergenceFailure(
                    "ias15: non-finite predictor-corrector error".into(),
                ));
            }
            if err < 1e-16 || (iter >= 2 && err >= prev_err) {
                break;
            }
            prev_err = err;
        }

        // Step-size control (Rein & Spiegel 2015, global eps_b).
        // When the 5th-order term `b[4]` is already well below 1e-5 * amax, a 15th-order
        // step is already at machine precision; any spike in `b[6]` above `b[5]`/`b[4]`
        // comes from ULP epoch-quantization jitter amplified by the 6th divided difference
        // (e.g. during ultra-close planetary flybys with external SPK ephemerides).
        let mut bmax: f64 = 0.0;
        let mut b5max: f64 = 0.0;
        let mut b4max: f64 = 0.0;
        let mut amax: f64 = 0.0;
        for i in 0..n_err {
            bmax = bmax.max(b[6][i].abs());
            b5max = b5max.max(b[5][i].abs());
            b4max = b4max.max(b[4][i].abs());
            for ak in a.iter() {
                amax = amax.max(ak[i].abs());
            }
        }
        let eff_bmax = if amax > 0.0 && b4max < 1e-5 * amax {
            bmax.min(b5max).min(b4max)
        } else {
            bmax
        };
        let mut dt_new = if eff_bmax > 0.0 && amax > 0.0 {
            dt * (settings.epsilon / (eff_bmax / amax)).powf(1.0 / 7.0)
        } else {
            dt / safety
        };
        if !dt_new.is_finite() {
            dt_new = dt / safety;
        }
        if dt_new.abs() < settings.min_dt {
            dt_new = dir * settings.min_dt;
        }
        if (dt_new / dt).abs() < safety && dt.abs() > settings.min_dt {
            rejections += 1;
            if rejections > 10_000 {
                return Err(StatOrbError::ConvergenceFailure(
                    "ias15: too many step rejections".into(),
                ));
            }
            scale_b(&mut b, dt_new / dt);
            dt = dt_new;
            continue;
        }

        let keep_going = observer(&StepView {
            t0: t + tc,
            dt,
            x0: x,
            xc: &xc,
            v0: v,
            vc: &vc,
            a0: &a[0],
            b: &b,
        })?;

        // Accept: compensated update of positions and velocities.
        for i in 0..n {
            let (dx, dv) = increments(dt, 1.0, v[i] + vc[i], a[0][i], &b, i);
            kahan_add(&mut x[i], &mut xc[i], dx);
            kahan_add(&mut v[i], &mut vc[i], dv);
        }
        kahan_add(&mut t, &mut tc, dt);
        steps += 1;
        if last || !keep_going {
            break;
        }
        if steps > settings.max_steps {
            return Err(StatOrbError::ConvergenceFailure(format!(
                "ias15: exceeded {} steps",
                settings.max_steps
            )));
        }
        if (dt_new / dt).abs() > 1.0 / safety {
            dt_new = dt / safety;
        }
        // Predict next step's b by re-expanding the current polynomial about h = 1.
        let q = dt_new / dt;
        for i in 0..n {
            let mut nb = [0.0; 7];
            let mut qp = 1.0;
            for (j, nbj) in nb.iter_mut().enumerate() {
                qp *= q;
                let mut s = 0.0;
                for (m, bm) in b.iter().enumerate().skip(j) {
                    s += binom(m + 1, j + 1) * bm[i];
                }
                *nbj = qp * s;
            }
            for j in 0..7 {
                b[j][i] = nb[j];
            }
        }
        dt = dt_new;
    }
    for i in 0..n {
        x[i] += xc[i];
        v[i] += vc[i];
    }
    Ok(())
}

/// Rescale the polynomial to a step of `q` times the length from the same start.
fn scale_b(b: &mut [Vec<f64>; 7], q: f64) {
    let mut qp = 1.0;
    for bk in b.iter_mut() {
        qp *= q;
        for x in bk.iter_mut() {
            *x *= qp;
        }
    }
}

/// Invert `b = C g` (unit upper-triangular in Newton order).
fn b_to_g(c: &[[f64; 7]; 7], b: &[Vec<f64>; 7], g: &mut [Vec<f64>; 7]) {
    let n = b[0].len();
    for i in 0..n {
        for k in (0..7).rev() {
            let mut s = b[k][i];
            for m in k + 1..7 {
                s -= c[m][k] * g[m][i];
            }
            g[k][i] = s / c[k][k];
        }
    }
}

/// IAS15 propagator: adaptive 15th-order Gauss-Radau integration with optional STM.
#[derive(Clone, Copy)]
pub struct GaussRadau15<'a> {
    pub force: &'a dyn ForceModel,
    /// Step-size control tolerance (Rein & Spiegel 2015 `epsilon`), default `1e-9`.
    pub epsilon: f64,
    /// Optional first step (days, sign ignored).
    pub initial_dt: Option<f64>,
    /// Smallest allowed step (days).
    pub min_dt: f64,
    /// Maximum number of accepted steps.
    pub max_steps: usize,
}

impl<'a> GaussRadau15<'a> {
    pub fn new(force: &'a dyn ForceModel) -> Self {
        Self {
            force,
            epsilon: 1e-9,
            initial_dt: None,
            min_dt: 1e-4,
            max_steps: 10_000_000,
        }
    }

    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    pub fn with_initial_dt(mut self, dt: f64) -> Self {
        self.initial_dt = Some(dt);
        self
    }

    fn settings(&self) -> Settings {
        Settings {
            epsilon: self.epsilon,
            initial_dt: self.initial_dt,
            min_dt: self.min_dt,
            max_steps: self.max_steps,
        }
    }

    fn run<O>(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
        stm: bool,
        observer: O,
    ) -> Result<(CartesianElements, Mat6)>
    where
        O: FnMut(&StepView<'_>) -> Result<bool>,
    {
        let span = to.sub_days(from);
        let n = if stm { 21 } else { 3 };
        let mut x = vec![0.0; n];
        let mut v = vec![0.0; n];
        x[..3].copy_from_slice(&state.pos.0);
        v[..3].copy_from_slice(&state.vel.0);
        if stm {
            for col in 0..6 {
                if col < 3 {
                    x[3 + 3 * col + col] = 1.0;
                } else {
                    v[3 + 3 * col + (col - 3)] = 1.0;
                }
            }
        }
        let force = self.force;
        let accel = |t: f64, xs: &[f64], vs: &[f64], out: &mut [f64]| -> Result<()> {
            let epoch = from.add_days(t);
            let r = Vec3::new(xs[0], xs[1], xs[2]);
            let vv = Vec3::new(vs[0], vs[1], vs[2]);
            if !stm {
                let acc = force.acceleration(epoch, r, vv)?;
                out[..3].copy_from_slice(&acc.0);
                return Ok(());
            }
            let (acc, dr, dv) = force.acceleration_and_partials(epoch, r, vv)?;
            out[..3].copy_from_slice(&acc.0);
            for col in 0..6 {
                let o = 3 + 3 * col;
                for i in 0..3 {
                    out[o + i] = dr[i][0] * xs[o]
                        + dr[i][1] * xs[o + 1]
                        + dr[i][2] * xs[o + 2]
                        + dv[i][0] * vs[o]
                        + dv[i][1] * vs[o + 1]
                        + dv[i][2] * vs[o + 2];
                }
            }
            Ok(())
        };
        integrate(&self.settings(), span, &mut x, &mut v, 3, accel, observer)?;
        let mut phi = Mat6::IDENTITY;
        if stm {
            for col in 0..6 {
                let o = 3 + 3 * col;
                for i in 0..3 {
                    phi.0[i][col] = x[o + i];
                    phi.0[3 + i][col] = v[o + i];
                }
            }
        }
        let out = CartesianElements::new(
            Vec3::new(x[0], x[1], x[2]),
            Vec3::new(v[0], v[1], v[2]),
            state.frame,
        );
        Ok((out, phi))
    }

    /// Simultaneously integrate the 6D Cartesian state, the 6x6 State Transition Matrix
    /// `Phi = dX(to) / dX(from)`, and the 6x3 non-gravitational parameter sensitivity matrix
    /// `S = dX(to) / d(A1, A2, A3)` using IAS15 on `3 * (1 + 6 + 3) = 30` coupled second-order
    /// equations:
    ///
    /// `d^2(dr/dA_k)/dt^2 = (da/dr)(dr/dA_k) + (da/dv)(dv/dA_k) + da/dA_k`
    ///
    /// with zero initial sensitivity conditions at `from`.
    pub fn propagate_with_augmented_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<(CartesianElements, Mat6, [[f64; 3]; 6])> {
        let span = to.sub_days(from);
        let mut x = vec![0.0; 30];
        let mut v = vec![0.0; 30];
        x[..3].copy_from_slice(&state.pos.0);
        v[..3].copy_from_slice(&state.vel.0);
        for col in 0..6 {
            if col < 3 {
                x[3 + 3 * col + col] = 1.0;
            } else {
                v[3 + 3 * col + (col - 3)] = 1.0;
            }
        }
        // S(from) = 0 (already zero-initialized in x[21..30], v[21..30]).
        let force = self.force;
        let accel = |t: f64, xs: &[f64], vs: &[f64], out: &mut [f64]| -> Result<()> {
            let epoch = from.add_days(t);
            let r = Vec3::new(xs[0], xs[1], xs[2]);
            let vv = Vec3::new(vs[0], vs[1], vs[2]);
            let (acc, dr, dv, dp) = force.accel_and_param_partials(epoch, r, vv)?;
            out[..3].copy_from_slice(&acc.0);
            for col in 0..6 {
                let o = 3 + 3 * col;
                for i in 0..3 {
                    out[o + i] = dr.0[i][0] * xs[o]
                        + dr.0[i][1] * xs[o + 1]
                        + dr.0[i][2] * xs[o + 2]
                        + dv.0[i][0] * vs[o]
                        + dv.0[i][1] * vs[o + 1]
                        + dv.0[i][2] * vs[o + 2];
                }
            }
            for k in 0..3 {
                let o = 21 + 3 * k;
                for i in 0..3 {
                    out[o + i] = dr.0[i][0] * xs[o]
                        + dr.0[i][1] * xs[o + 1]
                        + dr.0[i][2] * xs[o + 2]
                        + dv.0[i][0] * vs[o]
                        + dv.0[i][1] * vs[o + 1]
                        + dv.0[i][2] * vs[o + 2]
                        + dp[i][k];
                }
            }
            Ok(())
        };
        integrate(&self.settings(), span, &mut x, &mut v, 3, accel, |_| {
            Ok(true)
        })?;
        let mut phi = Mat6::IDENTITY;
        for col in 0..6 {
            let o = 3 + 3 * col;
            for i in 0..3 {
                phi.0[i][col] = x[o + i];
                phi.0[3 + i][col] = v[o + i];
            }
        }
        let mut sens = [[0.0; 3]; 6];
        for k in 0..3 {
            let o = 21 + 3 * k;
            for i in 0..3 {
                sens[i][k] = x[o + i];
                sens[3 + i][k] = v[o + i];
            }
        }
        let out = CartesianElements::new(
            Vec3::new(x[0], x[1], x[2]),
            Vec3::new(v[0], v[1], v[2]),
            state.frame,
        );
        Ok((out, phi, sens))
    }

    /// Propagate and report close approaches to `bodies` (heliocentric positions from
    /// `ephem` in the state's frame) whose minimum distance is below `threshold_au`.
    ///
    /// Each accepted step is scanned on the Radau nodes plus both ends for sign changes of
    /// the relative radial velocity `(r - r_b).(v - v_b)`; every bracketed minimum of the
    /// distance is located with Brent's minimisation (golden section + parabolic
    /// interpolation) on the step's dense output and polished with secant iterations on the
    /// relative radial velocity.
    pub fn propagate_with_close_approaches(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
        ephem: &dyn PlanetaryEphemeris,
        bodies: &[Body],
        threshold_au: f64,
    ) -> Result<(CartesianElements, Vec<CloseApproach>)> {
        self.propagate_with_close_approaches_inner(
            state,
            from,
            to,
            ephem,
            bodies,
            threshold_au,
            None,
        )
    }

    /// Propagate and report close approaches to `bodies`, stopping immediately if the
    /// trajectory enters the physical radius `stop_radius_au` of `stop_body` (recording
    /// the exact surface-entry impact epoch and relative velocity).
    #[allow(clippy::too_many_arguments)]
    pub fn propagate_with_close_approaches_until_impact(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
        ephem: &dyn PlanetaryEphemeris,
        bodies: &[Body],
        threshold_au: f64,
        stop_body: Body,
        stop_radius_au: f64,
    ) -> Result<(CartesianElements, Vec<CloseApproach>)> {
        self.propagate_with_close_approaches_inner(
            state,
            from,
            to,
            ephem,
            bodies,
            threshold_au,
            Some((stop_body, stop_radius_au)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn propagate_with_close_approaches_inner(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
        ephem: &dyn PlanetaryEphemeris,
        bodies: &[Body],
        threshold_au: f64,
        stop_on_impact: Option<(Body, f64)>,
    ) -> Result<(CartesianElements, Vec<CloseApproach>)> {
        let frame = state.frame;
        let mut found = Vec::new();
        let observer = |sv: &StepView<'_>| -> Result<bool> {
            for &body in bodies {
                let rel = |hh: f64| -> Result<(Vec3, Vec3)> {
                    let (r, v) = sv.pos_vel(0, hh);
                    let bs = ephem.body_state_heliocentric(
                        body,
                        from.add_days(sv.t0 + hh * sv.dt),
                        frame,
                    )?;
                    Ok((r - bs.pos(), v - bs.vel()))
                };
                let sgn = sv.dt.signum();
                let s_of = |hh: f64| -> Result<f64> {
                    let (dr, dv) = rel(hh)?;
                    Ok(sgn * dr.dot(dv))
                };
                let mut samples = Vec::with_capacity(9);
                for &hh in RADAU_NODES.iter().chain(std::iter::once(&1.0)) {
                    let (dr, dv) = rel(hh)?;
                    samples.push((hh, dr.norm(), sgn * dr.dot(dv), dv.norm()));
                }

                // Check for physical surface entry on `stop_body` before scanning minima so
                // direct impactors terminate immediately without traversing the planet's core.
                if let Some((stop_body, stop_r)) = stop_on_impact {
                    if body == stop_body && stop_r > 0.0 {
                        if let Some(hit_idx) = samples.iter().position(|&(_, d, _, _)| d <= stop_r)
                        {
                            let (h_imp, d_imp, v_imp) = if hit_idx == 0 {
                                let (h0, d0, _, v0) = samples[0];
                                (h0, d0, v0)
                            } else {
                                // Bracketed surface entry in [h_lo, h_hi]: d(h_lo) > stop_r >= d(h_hi).
                                let mut a = samples[hit_idx - 1].0;
                                let mut b = samples[hit_idx].0;
                                for _ in 0..52 {
                                    if (b - a).abs() <= 1e-13 {
                                        break;
                                    }
                                    let m = 0.5 * (a + b);
                                    let dm = rel(m)?.0.norm();
                                    if dm > stop_r {
                                        a = m;
                                    } else {
                                        b = m;
                                    }
                                }
                                let hm = 0.5 * (a + b);
                                let (dr, dv) = rel(hm)?;
                                (hm, dr.norm().min(stop_r), dv.norm())
                            };
                            found.push(CloseApproach {
                                body,
                                epoch: from.add_days(sv.t0 + h_imp * sv.dt),
                                distance_au: d_imp,
                                rel_vel_au_day: v_imp,
                            });
                            return Ok(false);
                        }
                    }
                }

                for w in samples.windows(2) {
                    let ((h0, d0, s0, v0), (h1, d1, s1, _)) = (w[0], w[1]);
                    if !(s0 < 0.0 && s1 >= 0.0) {
                        continue;
                    }
                    // Quick reject: the minimum cannot be closer than the closest end minus
                    // the relative speed times the interval.
                    let lower = d0.min(d1) - v0 * 2.0 * ((h1 - h0) * sv.dt).abs();
                    if lower > threshold_au {
                        continue;
                    }
                    let dist = |hh: f64| -> Result<f64> { Ok(rel(hh)?.0.norm()) };
                    let mut hm = brent_minimize(&dist, h0, h1, 1e-12)?;
                    // Polish with secant / bisection on the radial velocity (full precision).
                    hm = polish_root(&s_of, h0, h1, hm)?;
                    let (dr, dv) = rel(hm)?;
                    let d = dr.norm();
                    if d < threshold_au {
                        found.push(CloseApproach {
                            body,
                            epoch: from.add_days(sv.t0 + hm * sv.dt),
                            distance_au: d,
                            rel_vel_au_day: dv.norm(),
                        });
                        if let Some((stop_body, stop_r)) = stop_on_impact {
                            if body == stop_body && stop_r > 0.0 && d <= stop_r {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
            Ok(true)
        };
        let (out, _) = self.run(state, from, to, false, observer)?;
        Ok((out, found))
    }
}

/// Brent's (1973) derivative-free minimisation on `[a, b]` (golden section with
/// parabolic interpolation).
pub(crate) fn brent_minimize(
    f: &dyn Fn(f64) -> Result<f64>,
    a0: f64,
    b0: f64,
    tol: f64,
) -> Result<f64> {
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    let (mut a, mut b) = (a0.min(b0), a0.max(b0));
    let mut x = a + CGOLD * (b - a);
    let (mut w, mut v) = (x, x);
    let mut fx = f(x)?;
    let (mut fw, mut fv) = (fx, fx);
    let mut d: f64 = 0.0;
    let mut e: f64 = 0.0;
    for _ in 0..200 {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + 1e-15;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if !(p.abs() >= (0.5 * q * etemp).abs() || p <= q * (a - x) || p >= q * (b - x)) {
                d = p / q;
                let u = x + d;
                if u - a < tol2 || b - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                golden = false;
            }
        }
        if golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else {
            x + tol1.copysign(d)
        };
        let fu = f(u)?;
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    Ok(x)
}

/// Refine a sign change of `s` on `[lo, hi]` (s(lo) < 0 <= s(hi)) starting from `guess`,
/// using safeguarded secant (Illinois) iterations.
fn polish_root(s: &dyn Fn(f64) -> Result<f64>, lo: f64, hi: f64, guess: f64) -> Result<f64> {
    let (mut a, mut b) = (lo, hi);
    let (mut fa, mut fb) = (s(a)?, s(b)?);
    // Shrink the bracket around the guess first.
    let fg = s(guess)?;
    if fg < 0.0 {
        a = guess;
        fa = fg;
    } else {
        b = guess;
        fb = fg;
    }
    if fb == 0.0 {
        return Ok(b);
    }
    let mut side = 0i32;
    for _ in 0..100 {
        if (b - a).abs() <= 4.0 * f64::EPSILON * b.abs().max(1e-300) {
            break;
        }
        let mut c = (a * fb - b * fa) / (fb - fa);
        if !(c > a && c < b) {
            c = 0.5 * (a + b);
        }
        let fc = s(c)?;
        if fc == 0.0 {
            return Ok(c);
        }
        if fc < 0.0 {
            a = c;
            fa = fc;
            if side == -1 {
                fb *= 0.5;
            }
            side = -1;
        } else {
            b = c;
            fb = fc;
            if side == 1 {
                fa *= 0.5;
            }
            side = 1;
        }
    }
    Ok(if fa.abs() < fb.abs() { a } else { b })
}

impl Propagator for GaussRadau15<'_> {
    fn propagate_state(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<CartesianElements> {
        Ok(self.run(state, from, to, false, |_| Ok(true))?.0)
    }

    fn propagate_with_stm(
        &self,
        state: &CartesianElements,
        from: Epoch,
        to: Epoch,
    ) -> Result<(CartesianElements, Mat6)> {
        self.run(state, from, to, true, |_| Ok(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::forces::{NBodyForceModel, TwoBodyForceModel};
    use crate::test_util::*;
    use crate::{BulirschStoer, ForceConfig, UniversalTwoBody};
    use statorb_core::constants::GM_SUN;
    use statorb_core::Frame;

    fn state(q: f64, e: f64) -> CartesianElements {
        let (r, v) = perihelion_state(GM_SUN, q, e, 0.35, 1.2, 2.1);
        // Start off perihelion so that r.v != 0.
        let (r, v) = UniversalTwoBody::new(GM_SUN)
            .propagate_rv(r, v, 40.0)
            .unwrap();
        CartesianElements::new(r, v, Frame::Ecliptic)
    }

    #[test]
    fn radau_nodes_are_roots_and_basis_is_monic() {
        // P_7(x) + P_8(x) vanishes at x = 2h - 1 for the 7 interior nodes.
        let legendre = |n: usize, x: f64| {
            let (mut p0, mut p1) = (1.0, x);
            for k in 1..n {
                let p2 = ((2 * k + 1) as f64 * x * p1 - k as f64 * p0) / (k + 1) as f64;
                p0 = p1;
                p1 = p2;
            }
            p1
        };
        for &h in &RADAU_NODES[1..] {
            let x = 2.0 * h - 1.0;
            assert!((legendre(7, x) + legendre(8, x)).abs() < 1e-14, "node {h}");
        }
        let c = newton_to_monomial();
        for k in 0..7 {
            assert_eq!(c[k][k], 1.0);
        }
    }

    #[test]
    fn two_body_one_orbit_matches_universal() {
        let force = TwoBodyForceModel { mu: GM_SUN };
        let from = Epoch::J2000;
        for &(q, e) in &[(0.7, 0.3), (1.0, 0.0167), (0.2, 0.8)] {
            let s0 = state(q, e);
            let a = q / (1.0 - e);
            // One full orbit for the a = 1 AU case is 365.25 days.
            let to = from.add_days(365.25 * a.powf(1.5));
            let exact = UniversalTwoBody::new(GM_SUN)
                .propagate_state(&s0, from, to)
                .unwrap();
            let gr = GaussRadau15::new(&force)
                .propagate_state(&s0, from, to)
                .unwrap();
            let bs = BulirschStoer::new(&force)
                .propagate_state(&s0, from, to)
                .unwrap();
            let dg = (gr.pos - exact.pos).norm();
            let db = (bs.pos - exact.pos).norm();
            assert!(dg < 1e-12, "IAS15 q={q} e={e}: {dg:e} AU");
            assert!(db < 1e-12, "BS q={q} e={e}: {db:e} AU");
            assert!((gr.vel - exact.vel).norm() < 1e-14);
            assert!((bs.vel - exact.vel).norm() < 1e-14);
        }
    }

    #[test]
    fn two_body_hyperbolic_and_backward() {
        let force = TwoBodyForceModel { mu: GM_SUN };
        let from = Epoch::J2000;
        let s0 = state(0.9, 1.4);
        for &dt in &[200.0, -150.0] {
            let to = from.add_days(dt);
            let exact = UniversalTwoBody::new(GM_SUN)
                .propagate_state(&s0, from, to)
                .unwrap();
            let gr = GaussRadau15::new(&force)
                .propagate_state(&s0, from, to)
                .unwrap();
            let bs = BulirschStoer::new(&force)
                .propagate_state(&s0, from, to)
                .unwrap();
            assert!(
                (gr.pos - exact.pos).norm() < 1e-12,
                "{:e}",
                (gr.pos - exact.pos).norm()
            );
            assert!(
                (bs.pos - exact.pos).norm() < 1e-12,
                "{:e}",
                (bs.pos - exact.pos).norm()
            );
        }
    }

    #[test]
    fn variational_stm_matches_universal() {
        let force = TwoBodyForceModel { mu: GM_SUN };
        let from = Epoch::J2000;
        let to = from.add_days(365.25);
        let s0 = state(0.7, 0.3);
        let (exact, phi_exact) = UniversalTwoBody::new(GM_SUN)
            .propagate_with_stm(&s0, from, to)
            .unwrap();
        let (gr, phi_gr) = GaussRadau15::new(&force)
            .propagate_with_stm(&s0, from, to)
            .unwrap();
        let (bs, phi_bs) = BulirschStoer::new(&force)
            .propagate_with_stm(&s0, from, to)
            .unwrap();
        assert!((gr.pos - exact.pos).norm() < 1e-12);
        assert!((bs.pos - exact.pos).norm() < 1e-12);
        let eg = block_rel_err(&phi_gr, &phi_exact);
        let eb = block_rel_err(&phi_bs, &phi_exact);
        assert!(eg < 1e-9, "IAS15 STM rel err {eg:e}");
        assert!(eb < 1e-9, "BS STM rel err {eb:e}");
        assert!(symplectic_defect(&phi_gr) < 1e-10);
    }

    fn jupiter_model(eph: &CircularEphemeris) -> NBodyForceModel<'_> {
        let cfg = ForceConfig {
            perturbers: vec![Body::Jupiter],
            relativity: true,
            ..ForceConfig::default()
        };
        NBodyForceModel::new(eph, cfg, Frame::Ecliptic)
    }

    #[test]
    fn jupiter_perturbed_ias15_matches_bulirsch_stoer_and_is_reversible() {
        let eph = CircularEphemeris::jupiter();
        let model = jupiter_model(&eph);
        let from = Epoch::J2000.add_days(1000.0);
        let to = from.add_days(365.25);
        // Main-belt-like orbit reaching toward Jupiter.
        let s0 = state(2.2, 0.35);
        let gr = GaussRadau15::new(&model)
            .propagate_state(&s0, from, to)
            .unwrap();
        let bs = BulirschStoer::new(&model)
            .propagate_state(&s0, from, to)
            .unwrap();
        let d = (gr.pos - bs.pos).norm();
        assert!(d < 1e-11, "IAS15 vs BS: {d:e} AU");
        // Perturbation is actually felt.
        let kep = UniversalTwoBody::new(GM_SUN)
            .propagate_state(&s0, from, to)
            .unwrap();
        assert!((kep.pos - gr.pos).norm() > 1e-5);
        // Time reversibility.
        let back = GaussRadau15::new(&model)
            .propagate_state(&gr, to, from)
            .unwrap();
        let rb = (back.pos - s0.pos).norm();
        assert!(rb < 1e-12, "IAS15 forward-backward: {rb:e} AU");
        let back_bs = BulirschStoer::new(&model)
            .propagate_state(&bs, to, from)
            .unwrap();
        assert!((back_bs.pos - s0.pos).norm() < 1e-11);
    }

    #[test]
    fn jupiter_perturbed_stm_matches_finite_differences() {
        let eph = CircularEphemeris::jupiter();
        let model = jupiter_model(&eph);
        let from = Epoch::J2000;
        let to = from.add_days(200.0);
        let s0 = state(2.2, 0.35);
        let prop = GaussRadau15::new(&model);
        let (_, phi) = prop.propagate_with_stm(&s0, from, to).unwrap();
        let (_, phi_bs) = BulirschStoer::new(&model)
            .propagate_with_stm(&s0, from, to)
            .unwrap();
        assert!(
            block_rel_err(&phi_bs, &phi) < 1e-9,
            "{:e}",
            block_rel_err(&phi_bs, &phi)
        );
        let x0 = Vec6Arr::from_rv(s0.pos, s0.vel);
        let scales = [
            s0.pos.norm(),
            s0.pos.norm(),
            s0.pos.norm(),
            s0.vel.norm(),
            s0.vel.norm(),
            s0.vel.norm(),
        ];
        let fd = fd_jacobian6(&x0.0, &scales, 1e-4, |x| {
            let s = CartesianElements::new(
                Vec3::new(x[0], x[1], x[2]),
                Vec3::new(x[3], x[4], x[5]),
                Frame::Ecliptic,
            );
            let o = prop.propagate_state(&s, from, to).unwrap();
            [
                o.pos.0[0], o.pos.0[1], o.pos.0[2], o.vel.0[0], o.vel.0[1], o.vel.0[2],
            ]
        });
        let e = block_rel_err(&phi, &fd);
        assert!(e < 1e-7, "variational STM vs finite differences: {e:e}");
    }

    #[test]
    fn zero_span_is_identity() {
        let force = TwoBodyForceModel { mu: GM_SUN };
        let s0 = state(1.0, 0.1);
        let (s, phi) = GaussRadau15::new(&force)
            .propagate_with_stm(&s0, Epoch::J2000, Epoch::J2000)
            .unwrap();
        assert_eq!(s, s0);
        assert_eq!(phi, Mat6::IDENTITY);
    }

    #[test]
    fn close_approach_detection() {
        // Earth on a circular 1 AU orbit; asteroid on a Keplerian orbit crossing it.
        let eph = CircularEphemeris {
            bodies: vec![(Body::Earth, 1.0, 0.0)],
            mu: GM_SUN,
        };
        let force = TwoBodyForceModel { mu: GM_SUN };
        let from = Epoch::J2000;
        let t_ca = 60.0;
        // Place the asteroid 0.01 AU off Earth (out of plane) at t_ca with a velocity
        // differing from Earth's, then propagate it back to the start epoch.
        let e_ca = eph
            .body_state_heliocentric(Body::Earth, from.add_days(t_ca), Frame::Ecliptic)
            .unwrap();
        let r_ca = e_ca.pos() + Vec3::new(0.0, 0.0, 0.01);
        let v_ca = e_ca.vel() + Vec3::new(0.004, -0.002, 0.0);
        let kep = UniversalTwoBody::new(GM_SUN);
        let (r0, v0) = kep.propagate_rv(r_ca, v_ca, -t_ca).unwrap();
        let s0 = CartesianElements::new(r0, v0, Frame::Ecliptic);
        let to = from.add_days(150.0);

        // Brute-force reference: dense sampling + Brent on the analytical solution.
        let dist = |t: f64| -> Result<f64> {
            let (r, _) = kep.propagate_rv(r0, v0, t)?;
            let e = eph.body_state_heliocentric(Body::Earth, from.add_days(t), Frame::Ecliptic)?;
            Ok((r - e.pos()).norm())
        };
        let t_ref = brent_minimize(&dist, t_ca - 5.0, t_ca + 5.0, 1e-12).unwrap();
        let d_ref = dist(t_ref).unwrap();

        for &(a, b) in &[(from, to), (to, from)] {
            let start = if a == from {
                s0
            } else {
                kep.propagate_state(&s0, from, to).unwrap()
            };
            let (_, cas) = GaussRadau15::new(&force)
                .propagate_with_close_approaches(&start, a, b, &eph, &[Body::Earth], 0.1)
                .unwrap();
            assert_eq!(cas.len(), 1, "{cas:?}");
            let ca = cas[0];
            assert_eq!(ca.body, Body::Earth);
            assert!(
                (ca.epoch.sub_days(from) - t_ref).abs() < 1e-6,
                "{} vs {t_ref}",
                ca.epoch.sub_days(from)
            );
            assert!(
                (ca.distance_au - d_ref).abs() < 1e-12,
                "{} vs {d_ref}",
                ca.distance_au
            );
            assert!((ca.rel_vel_au_day - (0.004f64.hypot(0.002))).abs() < 1e-3);
        }
        // Threshold below the miss distance: nothing reported.
        let (_, none) = GaussRadau15::new(&force)
            .propagate_with_close_approaches(&s0, from, to, &eph, &[Body::Earth], 0.005)
            .unwrap();
        assert!(none.is_empty());
    }

    #[test]
    fn augmented_stm_matches_finite_differences_for_both_nongrav_models() {
        use crate::NonGravModel;

        let eph = CircularEphemeris::jupiter();
        let from = Epoch::J2000;
        let to = from.add_days(180.0);
        let s0 = state(0.95, 0.25);

        for (model, a0, step) in [
            (
                NonGravModel::CometaryMarsden,
                [1.5e-8, -4.0e-9, 2.0e-10],
                1e-10,
            ),
            (
                NonGravModel::YarkovskyInverseR2,
                [0.0, -4.6e-14, 0.0],
                1e-11,
            ),
            (
                NonGravModel::YarkovskyInverseR2,
                [2.8e-10, -5.0e-11, 1.0e-11],
                1e-11,
            ),
        ] {
            let make_model = |a: [f64; 3]| {
                let cfg = ForceConfig {
                    perturbers: vec![Body::Jupiter],
                    relativity: true,
                    non_grav_a1: a[0],
                    non_grav_a2: a[1],
                    non_grav_a3: a[2],
                    non_grav_model: model,
                };
                NBodyForceModel::new(&eph, cfg, Frame::Ecliptic)
            };

            let fm = make_model(a0);
            let prop = GaussRadau15::new(&fm);
            let (st_aug, phi_aug, sens) = prop.propagate_with_augmented_stm(&s0, from, to).unwrap();
            let (st_std, phi_std) = prop.propagate_with_stm(&s0, from, to).unwrap();
            assert!((st_aug.pos - st_std.pos).norm() < 1e-14);
            assert!((st_aug.vel - st_std.vel).norm() < 1e-15);
            assert!(block_rel_err(&phi_aug, &phi_std) < 1e-12);

            for k in 0..3 {
                let mut ap = a0;
                let mut am = a0;
                ap[k] += step;
                am[k] -= step;
                let fm_p = make_model(ap);
                let fm_m = make_model(am);
                let sp = GaussRadau15::new(&fm_p)
                    .propagate_state(&s0, from, to)
                    .unwrap();
                let sm = GaussRadau15::new(&fm_m)
                    .propagate_state(&s0, from, to)
                    .unwrap();
                let fd_r = (sp.pos - sm.pos) / (2.0 * step);
                let fd_v = (sp.vel - sm.vel) / (2.0 * step);
                let err_r = ((sens[0][k] - fd_r.x()).powi(2)
                    + (sens[1][k] - fd_r.y()).powi(2)
                    + (sens[2][k] - fd_r.z()).powi(2))
                .sqrt();
                let err_v = ((sens[3][k] - fd_v.x()).powi(2)
                    + (sens[4][k] - fd_v.y()).powi(2)
                    + (sens[5][k] - fd_v.z()).powi(2))
                .sqrt();
                let rel_r = err_r / fd_r.norm();
                let rel_v = err_v / fd_v.norm();
                assert!(
                    rel_r < 1e-7,
                    "{model:?} a0={a0:?} k={k} pos sensitivity rel err {rel_r:e}"
                );
                assert!(
                    rel_v < 1e-7,
                    "{model:?} a0={a0:?} k={k} vel sensitivity rel err {rel_v:e}"
                );
            }
        }
    }
}
