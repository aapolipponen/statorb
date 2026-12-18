#![forbid(unsafe_code)]

use rayon::prelude::*;
use statorb_core::constants::GM_SUN;
use statorb_core::{CartesianElements, Epoch, Frame, Mat6, Result, StatOrbError, Vec3, Vec6};
use statorb_dynamics::stt::{
    evaluate_stt_deviation, point_mass_accel_and_tensors, propagate_with_stt,
    third_body_accel_and_tensors, transport_gaussian_stt,
};
use statorb_dynamics::{BulirschStoer, ForceConfig, NBodyForceModel, NonGravModel, Propagator};
use statorb_ephem::{Body, PlanetaryEphemeris};

/// Deterministic circular coplanar planetary ephemeris for reproducible N-body tests.
struct MockPlanetaryEphemeris {
    bodies: Vec<(Body, f64, f64)>,
}

impl MockPlanetaryEphemeris {
    fn solar_subset() -> Self {
        Self {
            bodies: vec![
                (Body::Venus, 0.7233, 1.1),
                (Body::Mars, 1.5237, 2.3),
                (Body::Jupiter, 5.2034, 0.45),
                (Body::Saturn, 9.5371, -1.2),
            ],
        }
    }
}

impl PlanetaryEphemeris for MockPlanetaryEphemeris {
    fn body_state_heliocentric(&self, body: Body, epoch: Epoch, _frame: Frame) -> Result<Vec6> {
        let (_, a, phase) = self
            .bodies
            .iter()
            .find(|(b, _, _)| *b == body)
            .copied()
            .ok_or_else(|| StatOrbError::Ephemeris(format!("mock ephem missing {body:?}")))?;
        let n = (GM_SUN / (a * a * a)).sqrt();
        let dt = epoch.sub_days(Epoch::J2000);
        let theta = phase + n * dt;
        let (s, c) = theta.sin_cos();
        Ok(Vec6::new([a * c, a * s, 0.0, -a * n * s, a * n * c, 0.0]))
    }
}

/// Construct a heliocentric Cartesian state at perihelion of an orbit with `(q, e, inc, node, argp)`.
fn perihelion_cartesian(
    q: f64,
    e: f64,
    inc: f64,
    node: f64,
    argp: f64,
    frame: Frame,
) -> CartesianElements {
    let vq = (GM_SUN * (1.0 + e) / q).sqrt();
    let (si, ci) = inc.sin_cos();
    let (so, co) = node.sin_cos();
    let (sw, cw) = argp.sin_cos();
    let p = Vec3::new(co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si);
    let qv = Vec3::new(-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si);
    CartesianElements::new(q * p, vq * qv, frame)
}

/// Deterministic SplitMix64 PRNG for zero-dependency Monte Carlo testing.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_uniform(&mut self) -> f64 {
        // Map top 53 bits to (0, 1) strictly bounded away from 0.
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_normal_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_uniform();
        let u2 = self.next_uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

#[test]
fn point_mass_and_third_body_tensors_match_finite_differences() {
    let r = Vec3::new(1.35, -0.72, 0.41);
    let rk = Vec3::new(4.1, 2.8, -0.3);
    let mu_k = Body::Jupiter.gm_au3_day2();

    let (a, grad, tens) = third_body_accel_and_tensors(mu_k, r, rk).unwrap();
    let (a_pm, grad_pm, tens_pm) = point_mass_accel_and_tensors(GM_SUN, r).unwrap();

    // Check full index symmetry of T_{ijk}
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                assert!((tens_pm[i][j][k] - tens_pm[i][k][j]).abs() < 1e-15);
                assert!((tens_pm[i][j][k] - tens_pm[j][i][k]).abs() < 1e-15);
                assert!((tens_pm[i][j][k] - tens_pm[k][j][i]).abs() < 1e-15);
                assert!((tens[i][j][k] - tens[i][k][j]).abs() < 1e-18);
                assert!((tens[i][j][k] - tens[j][i][k]).abs() < 1e-18);
            }
        }
    }

    // Central finite differences on third-body acceleration and its gradient
    let h = 1e-5;
    let mut grad_err = 0.0_f64;
    let mut grad_scale = 0.0_f64;
    let mut tens_err = 0.0_f64;
    let mut tens_scale = 0.0_f64;

    for j in 0..3 {
        let mut rp = r;
        let mut rm = r;
        rp.0[j] += h;
        rm.0[j] -= h;
        let (ap, gp, _) = third_body_accel_and_tensors(mu_k, rp, rk).unwrap();
        let (am, gm, _) = third_body_accel_and_tensors(mu_k, rm, rk).unwrap();
        for i in 0..3 {
            let fd_g = (ap.0[i] - am.0[i]) / (2.0 * h);
            grad_err = grad_err.max((grad[i][j] - fd_g).abs());
            grad_scale = grad_scale.max(grad[i][j].abs());
            for k in 0..3 {
                let fd_t = (gp[i][k] - gm[i][k]) / (2.0 * h);
                tens_err = tens_err.max((tens[i][k][j] - fd_t).abs());
                tens_scale = tens_scale.max(tens[i][k][j].abs());
            }
        }
    }

    assert!(a.norm() > 0.0 && a_pm.norm() > 0.0);
    assert!(
        grad_err / grad_scale < 1e-9,
        "grad rel err {:e}",
        grad_err / grad_scale
    );
    assert!(
        tens_err / tens_scale < 1e-9,
        "tens rel err {:e}",
        tens_err / tens_scale
    );
    let _ = grad_pm;
}

#[test]
fn stt_all_216_entries_match_central_finite_differences_of_stm() {
    let ephem = MockPlanetaryEphemeris::solar_subset();
    let t0 = Epoch::J2000;
    let t1 = t0.add_days(95.0);

    // Eccentric, inclined perturbed orbit
    let state0 = perihelion_cartesian(0.68, 0.52, 0.31, 0.85, 1.15, Frame::Ecliptic);

    for &relativity in &[false, true] {
        let cfg = ForceConfig {
            perturbers: vec![Body::Venus, Body::Mars, Body::Jupiter, Body::Saturn],
            relativity,
            non_grav_a1: 0.0,
            non_grav_a2: 0.0,
            non_grav_a3: 0.0,
            non_grav_model: NonGravModel::CometaryMarsden,
        };

        let res = propagate_with_stt(&state0, t0, t1, &cfg, &ephem, 1e-13).unwrap();

        // Check exact symmetry in (a, b)
        for slice in &res.stt {
            for a in 0..6 {
                for b in 0..6 {
                    assert_eq!(slice[a][b], slice[b][a]);
                }
            }
        }

        // Compute central finite differences of STM wrt each initial state coordinate b:
        // Psi_{iab} = (Phi_{ia}(x0 + h e_b) - Phi_{ia}(x0 - h e_b)) / (2 h)
        let x0 = state0.to_vec6();
        let steps = [1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8];
        let mut fd_stt = [[[0.0_f64; 6]; 6]; 6];
        let mut fd_stm = [[0.0_f64; 6]; 6];

        for b in 0..6 {
            let h = steps[b];
            let mut xp = x0;
            let mut xm = x0;
            xp.0[b] += h;
            xm.0[b] -= h;

            let sp = CartesianElements::from_vec6(xp, state0.frame);
            let sm = CartesianElements::from_vec6(xm, state0.frame);

            let res_p = propagate_with_stt(&sp, t0, t1, &cfg, &ephem, 1e-13).unwrap();
            let res_m = propagate_with_stt(&sm, t0, t1, &cfg, &ephem, 1e-13).unwrap();

            let x1p = res_p.state.to_vec6();
            let x1m = res_m.state.to_vec6();
            for i in 0..6 {
                fd_stm[i][b] = (x1p.0[i] - x1m.0[i]) / (2.0 * h);
                for a in 0..6 {
                    fd_stt[i][a][b] = (res_p.stm.0[i][a] - res_m.stm.0[i][a]) / (2.0 * h);
                }
            }
        }

        // Measure relative error per physical 3x3x3 unit block (pos/vel combinations)
        let mut worst_stm_rel = 0.0_f64;
        for bi in 0..2 {
            for ba in 0..2 {
                let mut err = 0.0_f64;
                let mut scale = 0.0_f64;
                for ii in 0..3 {
                    for aa in 0..3 {
                        let i = 3 * bi + ii;
                        let a = 3 * ba + aa;
                        err = err.max((res.stm.0[i][a] - fd_stm[i][a]).abs());
                        scale = scale.max(fd_stm[i][a].abs());
                    }
                }
                worst_stm_rel = worst_stm_rel.max(err / scale.max(1e-30));
            }
        }
        assert!(
            worst_stm_rel < 1e-8,
            "relativity={relativity}: STM rel err {worst_stm_rel:e}"
        );

        let mut worst_stt_rel = 0.0_f64;
        for bi in 0..2 {
            for ba in 0..2 {
                for bb in 0..2 {
                    let mut err = 0.0_f64;
                    let mut scale = 0.0_f64;
                    for ii in 0..3 {
                        for aa in 0..3 {
                            for b_loc in 0..3 {
                                let i = 3 * bi + ii;
                                let a = 3 * ba + aa;
                                let b = 3 * bb + b_loc;
                                err = err.max((res.stt[i][a][b] - fd_stt[i][a][b]).abs());
                                scale = scale.max(fd_stt[i][a][b].abs());
                            }
                        }
                    }
                    worst_stt_rel = worst_stt_rel.max(err / scale.max(1e-30));
                }
            }
        }
        assert!(
            worst_stt_rel < 1e-6,
            "relativity={relativity}: STT rel err {worst_stt_rel:e}"
        );

        // Verify evaluate_stt_deviation drastically outperforms linear STM on a finite offset
        let dx0 = Vec6::new([2e-3, -1.5e-3, 1e-3, 3e-5, -2e-5, 1e-5]);
        let mut x0_pert = x0;
        for i in 0..6 {
            x0_pert.0[i] += dx0.0[i];
        }
        let s_pert = CartesianElements::from_vec6(x0_pert, state0.frame);
        let true_end = propagate_with_stt(&s_pert, t0, t1, &cfg, &ephem, 1e-13)
            .unwrap()
            .state
            .to_vec6();
        let nom_end = res.state.to_vec6();
        let true_dx1 = Vec6::new(std::array::from_fn(|i| true_end.0[i] - nom_end.0[i]));
        let lin_dx1 = res.stm.mul_vec(dx0);
        let stt_dx1 = evaluate_stt_deviation(&res, dx0);

        let lin_pos_err = (true_dx1.pos() - lin_dx1.pos()).norm();
        let stt_pos_err = (true_dx1.pos() - stt_dx1.pos()).norm();
        assert!(
            stt_pos_err < 0.05 * lin_pos_err,
            "relativity={relativity}: expected STT pos error ({stt_pos_err:e}) << linear ({lin_pos_err:e})"
        );
    }
}

#[test]
fn transport_gaussian_stt_matches_20000_monte_carlo_banana_distribution() {
    // Eccentric perihelion arc perturbed by Jupiter: strong along-track curvature produces a
    // clear banana-shaped uncertainty distribution whose mean shifts off the nominal orbit.
    let ephem = MockPlanetaryEphemeris::solar_subset();
    let t0 = Epoch::J2000;
    let t1 = t0.add_days(220.0);
    let state0 = perihelion_cartesian(0.55, 0.62, 0.18, 0.5, 0.9, Frame::Ecliptic);

    let cfg = ForceConfig {
        perturbers: vec![Body::Jupiter, Body::Mars],
        relativity: false,
        non_grav_a1: 0.0,
        non_grav_a2: 0.0,
        non_grav_a3: 0.0,
        non_grav_model: NonGravModel::CometaryMarsden,
    };

    let stt_res = propagate_with_stt(&state0, t0, t1, &cfg, &ephem, 1e-13).unwrap();

    // Non-diagonal correlated initial Gaussian covariance (large enough for strong banana
    // curvature, small enough to remain in the well-resolved 2nd-order regime).
    let sig = [4.5e-3, 3.8e-3, 2.5e-3, 8.0e-5, 1.0e-4, 4.5e-5];
    let mut cov0_arr = [[0.0_f64; 6]; 6];
    for i in 0..6 {
        cov0_arr[i][i] = sig[i] * sig[i];
    }
    // Add off-diagonal correlations
    cov0_arr[0][4] = 0.45 * sig[0] * sig[4];
    cov0_arr[4][0] = cov0_arr[0][4];
    cov0_arr[1][3] = -0.35 * sig[1] * sig[3];
    cov0_arr[3][1] = cov0_arr[1][3];
    let cov0 = Mat6(cov0_arr);

    let moments = transport_gaussian_stt(&stt_res, &cov0);
    let chol = cov0.cholesky().unwrap();

    // Generate 20,000 Gaussian samples (10,000 antithetic pairs +z, -z)
    const N_PAIRS: usize = 10_000;
    const N_SAMPLES: usize = 2 * N_PAIRS;
    let mut rng = SplitMix64(0x57A7_0AB2_0261_2160);
    let mut deltas = Vec::with_capacity(N_SAMPLES);
    for _ in 0..N_PAIRS {
        let (z0, z1) = rng.next_normal_pair();
        let (z2, z3) = rng.next_normal_pair();
        let (z4, z5) = rng.next_normal_pair();
        let z = Vec6::new([z0, z1, z2, z3, z4, z5]);
        let dx = chol.mul_vec(z);
        let neg_dx = Vec6::new(std::array::from_fn(|i| -dx.0[i]));
        deltas.push(dx);
        deltas.push(neg_dx);
    }

    let x0_nom = state0.to_vec6();
    let x1_nom = stt_res.state.to_vec6();
    let force_model = NBodyForceModel::new(&ephem, cfg.clone(), state0.frame);
    let bs = BulirschStoer::new(&force_model).with_tolerance(1e-11);

    let propagated: Vec<Vec6> = deltas
        .par_iter()
        .map(|dx| {
            let x_init = Vec6::new(std::array::from_fn(|i| x0_nom.0[i] + dx.0[i]));
            let elem = CartesianElements::from_vec6(x_init, state0.frame);
            let out = bs.propagate_state(&elem, t0, t1).unwrap();
            let x_out = out.to_vec6();
            Vec6::new(std::array::from_fn(|i| x_out.0[i] - x1_nom.0[i]))
        })
        .collect();

    // Sample mean shift from the 20,000 nonlinear trajectories
    let mut mc_mean_shift = [0.0_f64; 6];
    for d in &propagated {
        for i in 0..6 {
            mc_mean_shift[i] += d.0[i];
        }
    }
    for m in &mut mc_mean_shift {
        *m /= N_SAMPLES as f64;
    }

    // Sample covariance from the 20,000 nonlinear trajectories
    let mut mc_cov = [[0.0_f64; 6]; 6];
    for d in &propagated {
        let c: [f64; 6] = std::array::from_fn(|i| d.0[i] - mc_mean_shift[i]);
        for i in 0..6 {
            for j in 0..6 {
                mc_cov[i][j] += c[i] * c[j];
            }
        }
    }
    let denom = (N_SAMPLES - 1) as f64;
    for row in &mut mc_cov {
        for v in row.iter_mut() {
            *v /= denom;
        }
    }

    // Empirical initial covariance of the drawn samples (differs from cov0 by O(1/sqrt(N_PAIRS))
    // Monte Carlo sampling noise).
    let mut mc_cov0_arr = [[0.0_f64; 6]; 6];
    for dx in &deltas {
        for i in 0..6 {
            for j in 0..6 {
                mc_cov0_arr[i][j] += dx.0[i] * dx.0[j];
            }
        }
    }
    for row in &mut mc_cov0_arr {
        for v in row.iter_mut() {
            *v /= N_SAMPLES as f64;
        }
    }
    let moments_empirical_p0 = transport_gaussian_stt(&stt_res, &Mat6(mc_cov0_arr));

    // 1. Verify the banana curvature produces a genuinely significant mean shift
    //    (linear STM predicts zero mean shift!)
    let mc_shift_pos = Vec3::new(mc_mean_shift[0], mc_mean_shift[1], mc_mean_shift[2]);
    let stt_shift_pos = moments.mean_shift.pos();
    let mc_shift_vel = Vec3::new(mc_mean_shift[3], mc_mean_shift[4], mc_mean_shift[5]);
    let stt_shift_vel = moments.mean_shift.vel();

    let pos_sigma = (mc_cov[0][0] + mc_cov[1][1] + mc_cov[2][2]).sqrt();
    assert!(
        mc_shift_pos.norm() > 0.02 * pos_sigma,
        "expected visible banana mean shift: shift={:e}, pos_sigma={:e}",
        mc_shift_pos.norm(),
        pos_sigma
    );

    // 2. Verify STT analytical mean shift matches 20,000-sample MC mean shift within
    //    Monte Carlo sampling error (< 6% vs nominal cov0, < 2% vs exact empirical initial cov0).
    let pos_shift_rel_err = (stt_shift_pos - mc_shift_pos).norm() / mc_shift_pos.norm();
    let vel_shift_rel_err = (stt_shift_vel - mc_shift_vel).norm() / mc_shift_vel.norm();
    assert!(
        pos_shift_rel_err < 0.06,
        "STT pos mean shift rel err {pos_shift_rel_err:e} (stt={stt_shift_pos:?}, mc={mc_shift_pos:?})"
    );
    assert!(
        vel_shift_rel_err < 0.06,
        "STT vel mean shift rel err {vel_shift_rel_err:e} (stt={stt_shift_vel:?}, mc={mc_shift_vel:?})"
    );
    let emp_pos_shift_err =
        (moments_empirical_p0.mean_shift.pos() - mc_shift_pos).norm() / mc_shift_pos.norm();
    let emp_vel_shift_err =
        (moments_empirical_p0.mean_shift.vel() - mc_shift_vel).norm() / mc_shift_vel.norm();
    assert!(
        emp_pos_shift_err < 0.02,
        "STT (empirical P0) pos mean shift rel err {emp_pos_shift_err:e}"
    );
    assert!(
        emp_vel_shift_err < 0.02,
        "STT (empirical P0) vel mean shift rel err {emp_vel_shift_err:e}"
    );

    // 3. Verify mean_state == x_nom + mean_shift
    for i in 0..6 {
        assert!((moments.mean_state.0[i] - (x1_nom.0[i] + moments.mean_shift.0[i])).abs() < 1e-15);
    }

    // 4. Verify STT covariance matches MC covariance closely AND improves over linear covariance
    //    (compare position 3x3 block and velocity 3x3 block Frobenius norms).
    let block_frob = |a: &[[f64; 6]; 6], b: &[[f64; 6]; 6], r0: usize, c0: usize| -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                let d = a[r0 + i][c0 + j] - b[r0 + i][c0 + j];
                s += d * d;
            }
        }
        s.sqrt()
    };
    let zero6 = [[0.0; 6]; 6];
    let pos_cov_norm = block_frob(&mc_cov, &zero6, 0, 0);
    let vel_cov_norm = block_frob(&mc_cov, &zero6, 3, 3);

    let stt_pos_cov_rel = block_frob(&moments.cov_stt.0, &mc_cov, 0, 0) / pos_cov_norm;
    let lin_pos_cov_rel = block_frob(&moments.cov_linear.0, &mc_cov, 0, 0) / pos_cov_norm;
    let stt_vel_cov_rel = block_frob(&moments.cov_stt.0, &mc_cov, 3, 3) / vel_cov_norm;
    let emp_stt_pos_cov_rel =
        block_frob(&moments_empirical_p0.cov_stt.0, &mc_cov, 0, 0) / pos_cov_norm;
    let emp_lin_pos_cov_rel =
        block_frob(&moments_empirical_p0.cov_linear.0, &mc_cov, 0, 0) / pos_cov_norm;

    assert!(
        stt_pos_cov_rel < 0.05,
        "STT pos cov rel err {stt_pos_cov_rel:e} (linear was {lin_pos_cov_rel:e})"
    );
    assert!(
        stt_vel_cov_rel < 0.05,
        "STT vel cov rel err {stt_vel_cov_rel:e}"
    );
    assert!(
        emp_stt_pos_cov_rel < 0.02 && emp_stt_pos_cov_rel < emp_lin_pos_cov_rel,
        "expected empirical-P0 STT pos cov ({emp_stt_pos_cov_rel:e}) < 0.02 and < linear ({emp_lin_pos_cov_rel:e})"
    );
}

#[test]
fn zero_span_and_backward_roundtrip() {
    let ephem = MockPlanetaryEphemeris::solar_subset();
    let t0 = Epoch::J2000;
    let t1 = t0.add_days(45.0);
    let state0 = perihelion_cartesian(0.9, 0.35, 0.2, 0.4, 0.7, Frame::Ecliptic);
    let cfg = ForceConfig {
        perturbers: vec![Body::Jupiter],
        relativity: false,
        non_grav_a1: 0.0,
        non_grav_a2: 0.0,
        non_grav_a3: 0.0,
        non_grav_model: NonGravModel::CometaryMarsden,
    };

    // Zero time span
    let z = propagate_with_stt(&state0, t0, t0, &cfg, &ephem, 1e-12).unwrap();
    assert_eq!(z.state, state0);
    assert_eq!(z.stm, Mat6::IDENTITY);
    assert_eq!(z.stt, [[[0.0; 6]; 6]; 6]);

    // Forward then backward roundtrip
    let fwd = propagate_with_stt(&state0, t0, t1, &cfg, &ephem, 1e-13).unwrap();
    let bwd = propagate_with_stt(&fwd.state, t1, t0, &cfg, &ephem, 1e-13).unwrap();

    assert!((bwd.state.pos - state0.pos).norm() < 1e-11);
    assert!((bwd.state.vel - state0.vel).norm() < 1e-13);

    let prod = bwd.stm.mul_mat(fwd.stm);
    let mut id_err = 0.0_f64;
    for (i, row) in prod.0.iter().enumerate() {
        for (j, &val) in row.iter().enumerate() {
            let target = if i == j { 1.0 } else { 0.0 };
            id_err = id_err.max((val - target).abs());
        }
    }
    assert!(id_err < 1e-9, "Phi_bwd * Phi_fwd identity error {id_err:e}");
}

/// Five-point (4th-order) central difference of a vector-valued function along axis `j`.
fn fd5<const N: usize>(f: &dyn Fn(Vec3) -> [f64; N], x: Vec3, j: usize, h: f64) -> [f64; N] {
    let shift = |s: f64| {
        let mut y = x;
        y.0[j] += s * h;
        f(y)
    };
    let (p1, m1, p2, m2) = (shift(1.0), shift(-1.0), shift(2.0), shift(-2.0));
    std::array::from_fn(|i| (8.0 * (p1[i] - m1[i]) - (p2[i] - m2[i])) / (12.0 * h))
}

#[test]
fn earth_j2_tensors_match_nbody_model_and_finite_differences() {
    use statorb_dynamics::forces::earth_j2_acceleration_and_partials;
    use statorb_dynamics::stt::earth_j2_accel_and_tensors;

    let km = 1.0 / statorb_core::constants::AU_KM;
    for frame in [Frame::Equatorial, Frame::Ecliptic] {
        let pole = Frame::rotate_vec3(Vec3::Z, Frame::Equatorial, frame);
        let r_earth = Vec3::new(-0.98, -0.21, 0.0);
        let offsets = [
            Vec3::new(31_000.0, -18_500.0, 12_000.0) * km, // Apophis-like 38,000 km perigee
            Vec3::new(-7_000.0, 2_000.0, -3_500.0) * km,   // low LEO-like altitude
            Vec3::new(0.004, 0.009, -0.006),               // ~0.01 AU, near the J2 cut-off
        ];
        for offset in offsets {
            // Feed both implementations the bit-identical geocentric displacement.
            let pos = r_earth + offset;
            let d = pos - r_earth;
            let (a, grad, tens) = earth_j2_accel_and_tensors(d, pole);

            // Acceleration and gradient agree with the N-body force model's J2 term.
            let (a_ref, g_ref) = earth_j2_acceleration_and_partials(pos, r_earth, pole);
            assert!((a - a_ref).norm() <= 1e-14 * a_ref.norm());
            let g_scale = g_ref.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
            for i in 0..3 {
                for j in 0..3 {
                    assert!((grad[i][j] - g_ref[i][j]).abs() <= 1e-13 * g_scale);
                }
            }

            // 4th-order central differences: gradient of a, and gradient of A.
            let h = 5e-4 * d.norm();
            let acc = |x: Vec3| earth_j2_accel_and_tensors(x, pole).0 .0;
            let grd = |x: Vec3| {
                let g = earth_j2_accel_and_tensors(x, pole).1;
                std::array::from_fn::<f64, 9, _>(|n| g[n / 3][n % 3])
            };
            let t_scale = tens
                .iter()
                .flatten()
                .flatten()
                .fold(0.0_f64, |m, v| m.max(v.abs()));
            let mut grad_err = 0.0_f64;
            let mut tens_err = 0.0_f64;
            for j in 0..3 {
                let da = fd5(&acc, d, j, h);
                let dg = fd5(&grd, d, j, h);
                for i in 0..3 {
                    grad_err = grad_err.max((grad[i][j] - da[i]).abs());
                    for k in 0..3 {
                        // FD along j of A_{ik} = T_{ikj}
                        tens_err = tens_err.max((tens[i][k][j] - dg[3 * i + k]).abs());
                    }
                }
            }
            let grad_rel = grad_err / g_scale;
            let tens_rel = tens_err / t_scale;
            eprintln!(
                "{frame:?} |d|={:.3e} AU: J2 grad FD rel {grad_rel:.2e}, tensor FD rel {tens_rel:.2e}",
                d.norm()
            );
            assert!(
                grad_rel < 1e-9,
                "{frame:?} J2 gradient FD rel err {grad_rel:e}"
            );
            assert!(
                tens_rel < 1e-9,
                "{frame:?} J2 tensor FD rel err {tens_rel:e}"
            );

            // Complete symmetry of the third derivative of the J2 potential.
            for i in 0..3 {
                for j in 0..3 {
                    for k in 0..3 {
                        assert_eq!(tens[i][j][k], tens[i][k][j]);
                        assert_eq!(tens[i][j][k], tens[j][i][k]);
                    }
                }
            }
        }
    }
}

#[test]
fn stt_matches_ias15_through_apophis_like_38000_km_earth_flyby() {
    use statorb_dynamics::GaussRadau15;

    let km = 1.0 / statorb_core::constants::AU_KM;
    let ephem = MockPlanetaryEphemeris {
        bodies: vec![
            (Body::Venus, 0.7233, 1.1),
            (Body::Earth, 1.0, 0.3),
            (Body::Mars, 1.5237, 2.3),
            (Body::Jupiter, 5.2034, 0.45),
        ],
    };
    // Ecliptic integration frame: the mock planets orbit in its xy-plane, so the Earth pole
    // is tilted by the obliquity and the J2 field is non-axisymmetric about the orbit plane.
    let frame = Frame::Ecliptic;
    let cfg = ForceConfig {
        perturbers: vec![Body::Venus, Body::Earth, Body::Mars, Body::Jupiter],
        relativity: true,
        non_grav_a1: 0.0,
        non_grav_a2: 0.0,
        non_grav_a3: 0.0,
        non_grav_model: NonGravModel::CometaryMarsden,
    };
    let model = NBodyForceModel::new(&ephem, cfg.clone(), frame);
    let ias = GaussRadau15::new(&model).with_epsilon(1e-11);

    // Perigee state: 38,000 km from Earth's centre, 7.4 km/s geocentric, inclined to the equator.
    let t_ca = Epoch::J2000.add_days(12.0);
    let earth = ephem
        .body_state_heliocentric(Body::Earth, t_ca, frame)
        .unwrap();
    let u = Vec3::new(0.62, -0.48, 0.62);
    let u = u * (1.0 / u.norm());
    let w = Vec3::new(0.55, 0.83, 0.0);
    let w = w - u * w.dot(u);
    let w = w * (1.0 / w.norm());
    let v_rel = 7.4 * 86_400.0 * km;
    let peri = CartesianElements::new(
        earth.pos() + u * (38_000.0 * km),
        earth.vel() + w * v_rel,
        frame,
    );
    let t0 = t_ca.add_days(-8.0);
    let t1 = t_ca.add_days(8.0);
    let state0 = ias.propagate_state(&peri, t_ca, t0).unwrap();

    let stt = propagate_with_stt(&state0, t0, t1, &cfg, &ephem, 1e-11).unwrap();
    let (ref_state, ref_stm) = ias.propagate_with_stm(&state0, t0, t1).unwrap();

    // The reference arc really passes ~38,000 km from the geocentre at t_ca.
    let at_ca = ias.propagate_state(&state0, t0, t_ca).unwrap();
    let d_ca = (at_ca.pos - earth.pos()).norm() / km;
    assert!(
        (d_ca - 38_000.0).abs() < 50.0,
        "flyby distance {d_ca:.1} km"
    );

    let dr = (stt.state.pos - ref_state.pos).norm();
    let dv = (stt.state.vel - ref_state.vel).norm();
    assert!(
        dr < 1e-9,
        "STT vs IAS15 position diff {dr:e} AU ({:.3} m)",
        dr / km * 1e3
    );
    assert!(dv < 1e-10, "STT vs IAS15 velocity diff {dv:e} AU/d");

    let mut worst_stm_rel = 0.0_f64;
    for bi in 0..2 {
        for ba in 0..2 {
            let mut err = 0.0_f64;
            let mut scale = 0.0_f64;
            for ii in 0..3 {
                for aa in 0..3 {
                    let (i, a) = (3 * bi + ii, 3 * ba + aa);
                    err = err.max((stt.stm.0[i][a] - ref_stm.0[i][a]).abs());
                    scale = scale.max(ref_stm.0[i][a].abs());
                }
            }
            worst_stm_rel = worst_stm_rel.max(err / scale.max(1e-30));
        }
    }
    eprintln!(
        "38,000 km flyby: STT vs IAS15 |dr| = {:.3} m, |dv| = {dv:.2e} AU/d, STM rel {worst_stm_rel:.2e}",
        dr / km * 1e3
    );
    assert!(
        worst_stm_rel < 1e-6,
        "STT vs IAS15 STM rel err {worst_stm_rel:e}"
    );
}

#[test]
fn stt_ultra_close_lunar_passage_does_not_underflow_at_default_tol() {
    use statorb_core::constants::{AU_KM, DAY_SEC};
    use statorb_dynamics::GaussRadau15;
    use statorb_ephem::AnalyticalEphemeris;

    let ephem = AnalyticalEphemeris::new();
    let frame = Frame::Ecliptic;
    let t_ca = Epoch::from_mjd(63_596.0, statorb_core::TimeScale::Tt);
    let moon = ephem
        .body_state_heliocentric(Body::Moon, t_ca, frame)
        .unwrap();
    let km = 1.0 / AU_KM;
    let v_rel = 12.0 * DAY_SEC / AU_KM; // ~12 km/s lunar flyby (2024 YR4 regime)

    let cfg = ForceConfig {
        perturbers: vec![Body::Earth, Body::Moon, Body::Jupiter],
        relativity: true,
        ..ForceConfig::default()
    };
    let force = NBodyForceModel::new(&ephem, cfg.clone(), frame);
    let ias = GaussRadau15::new(&force);

    // 1,500 km lunar pericenter (d/r ~ 1e-5, where 1/d^7 IEEE-754 cancellation floor ~ 1e-9).
    let peri = CartesianElements::new(
        moon.pos() + Vec3::new(0.0, 0.0, 1_500.0 * km),
        moon.vel() + Vec3::new(v_rel, 0.0, 0.0),
        frame,
    );
    let t0 = t_ca.add_days(-10.0);
    let t1 = t_ca.add_days(2.0);
    let state0 = ias.propagate_state(&peri, t_ca, t0).unwrap();

    // Must succeed cleanly at default tol = 1e-11 without step-size underflow.
    let stt = propagate_with_stt(&state0, t0, t1, &cfg, &ephem, 1e-11).unwrap();
    let ref_state = ias.propagate_state(&state0, t0, t1).unwrap();
    let dr_km = (stt.state.pos - ref_state.pos).norm() * AU_KM;
    assert!(
        dr_km < 1.0,
        "ultra-close lunar STT vs IAS15 diff = {dr_km:.3} km"
    );
    assert!(stt.stt[0][0][0].is_finite());
}
