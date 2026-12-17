#![forbid(unsafe_code)]

use statorb_core::ad::{
    grad, hessian, jacobian, point_mass_force_tensor_ad, vector_hessian, Dual, Jet2,
};
use statorb_core::constants::GM_SUN;

/// 4th-order central finite-difference gradient and Hessian for a scalar function `f: R^N -> R`.
///
/// Uses `h_grad = 1e-4` for 1st derivatives (truncation O(h^4) ~ 1e-16, roundoff ~ 1e-12) and
/// `h_hess = 2.5e-3` for 2nd derivatives (optimal O(eps^(2/3)) ~ 1e-10 balance between
/// 4th-order truncation O(h^4) and roundoff O(eps / h^2)).
fn fd_grad_and_hessian<const N: usize>(
    f: &dyn Fn([f64; N]) -> f64,
    x: [f64; N],
    h_grad: f64,
) -> ([f64; N], [[f64; N]; N]) {
    let f0 = f(x);
    let mut g = [0.0; N];
    let mut hess = [[0.0; N]; N];
    let h_hess = 2.5e-3;

    for i in 0..N {
        let mut xp1 = x;
        let mut xm1 = x;
        let mut xp2 = x;
        let mut xm2 = x;
        xp1[i] += h_grad;
        xm1[i] -= h_grad;
        xp2[i] += 2.0 * h_grad;
        xm2[i] -= 2.0 * h_grad;
        g[i] = (8.0 * (f(xp1) - f(xm1)) - (f(xp2) - f(xm2))) / (12.0 * h_grad);

        let mut hp1 = x;
        let mut hm1 = x;
        let mut hp2 = x;
        let mut hm2 = x;
        hp1[i] += h_hess;
        hm1[i] -= h_hess;
        hp2[i] += 2.0 * h_hess;
        hm2[i] -= 2.0 * h_hess;
        hess[i][i] = (-f(hp2) + 16.0 * f(hp1) - 30.0 * f0 + 16.0 * f(hm1) - f(hm2))
            / (12.0 * h_hess * h_hess);
    }

    // 4th-order mixed partial via Richardson extrapolation on central differences.
    let h_mix = 4.0e-3;
    let h_mix_half = 0.5 * h_mix;
    for i in 0..N {
        for j in (i + 1)..N {
            let mixed = |step: f64| {
                let mut xpp = x;
                let mut xpm = x;
                let mut xmp = x;
                let mut xmm = x;
                xpp[i] += step;
                xpp[j] += step;
                xpm[i] += step;
                xpm[j] -= step;
                xmp[i] -= step;
                xmp[j] += step;
                xmm[i] -= step;
                xmm[j] -= step;
                (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4.0 * step * step)
            };
            let d1 = mixed(h_mix);
            let d2 = mixed(h_mix_half);
            let hij = (4.0 * d2 - d1) / 3.0;
            hess[i][j] = hij;
            hess[j][i] = hij;
        }
    }

    (g, hess)
}

fn max_abs_diff_vec<const N: usize>(a: &[f64; N], b: &[f64; N]) -> f64 {
    let mut err = 0.0_f64;
    for i in 0..N {
        err = err.max((a[i] - b[i]).abs());
    }
    err
}

fn max_rel_diff_mat<const N: usize>(a: &[[f64; N]; N], b: &[[f64; N]; N]) -> f64 {
    let mut err = 0.0_f64;
    let mut scale = 1.0_f64;
    for i in 0..N {
        for j in 0..N {
            err = err.max((a[i][j] - b[i][j]).abs());
            scale = scale.max(b[i][j].abs());
        }
    }
    err / scale
}

#[test]
fn elementary_functions_match_finite_differences() {
    let x = [0.62, -0.45, 1.35];

    let eval_f64 = |v: [f64; 3]| -> f64 {
        let a = v[0];
        let b = v[1];
        let c = v[2];
        (a.sin() * b.cos() + (c + 1.0).ln().exp() * a.hypot(b))
            / (1.5 + c.powi(2) + (a * 0.5).asin() - (b * 0.4).acos())
            + (a * c).atan2(b + 2.0)
            + (c * 0.3).tan()
            + b.abs().sqrt()
            + (c + 0.5).recip()
            + (a + 1.0).powi(3)
            + (b.abs() + 0.2).atan()
    };

    let (val_d, grad_d) = grad(
        |v: [Dual<3>; 3]| {
            let a = v[0];
            let b = v[1];
            let c = v[2];
            let (sa, _) = a.sin_cos();
            let (_, cb) = b.sin_cos();
            (sa * cb + (c + 1.0).ln().exp() * a.hypot(b))
                / (1.5 + c.powi(2) + (a * 0.5).asin() - (b * 0.4).acos())
                + (a * c).atan2(b + 2.0)
                + (c * 0.3).tan()
                + b.abs().sqrt()
                + (c + 0.5).recip()
                + (a + 1.0).powi(3)
                + (b.abs() + 0.2).atan()
        },
        x,
    );

    let (val_j, grad_j, hess_j) = hessian(
        |v: [Jet2<3>; 3]| {
            let a = v[0];
            let b = v[1];
            let c = v[2];
            let (sa, _) = a.sin_cos();
            let (_, cb) = b.sin_cos();
            (sa * cb + (c + 1.0).ln().exp() * a.hypot(b))
                / (1.5 + c.powi(2) + (a * 0.5).asin() - (b * 0.4).acos())
                + (a * c).atan2(b + 2.0)
                + (c * 0.3).tan()
                + b.abs().sqrt()
                + (c + 0.5).recip()
                + (a + 1.0).powi(3)
                + (b.abs() + 0.2).atan()
        },
        x,
    );

    let f0 = eval_f64(x);
    let (fd_g, fd_h) = fd_grad_and_hessian(&eval_f64, x, 1e-4);

    assert!((val_d - f0).abs() < 1e-14);
    assert!((val_j - f0).abs() < 1e-14);
    assert!(max_abs_diff_vec(&grad_d, &grad_j) < 1e-14);
    assert!(
        max_abs_diff_vec(&grad_d, &fd_g) < 1e-10,
        "grad_d={grad_d:?} fd_g={fd_g:?}"
    );
    assert!(
        max_rel_diff_mat(&hess_j, &fd_h) < 1e-9,
        "hess_j={hess_j:?} fd_h={fd_h:?}"
    );

    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(hess_j[i][j], hess_j[j][i], "Hessian must be symmetric");
        }
    }
}

#[test]
fn scalar_and_assign_operators_consistent() {
    let x = [1.7, -2.3];
    let f_f64 = |v: [f64; 2]| -> f64 {
        let mut acc = 3.0 - v[0];
        acc += 2.5 * v[1];
        acc -= 0.7;
        acc *= 4.0 / (v[0] + 5.0);
        acc /= 1.2 + v[1] * v[1];
        -acc + 1.5 / v[0] - v[1] / 2.0
    };
    let (vd, gd) = grad(
        |v: [Dual<2>; 2]| {
            let mut acc = 3.0 - v[0];
            acc += 2.5 * v[1];
            acc -= 0.7;
            acc *= 4.0 / (v[0] + 5.0);
            acc /= 1.2 + v[1] * v[1];
            -acc + 1.5 / v[0] - v[1] / 2.0
        },
        x,
    );
    let (vj, gj, hj) = hessian(
        |v: [Jet2<2>; 2]| {
            let mut acc = 3.0 - v[0];
            acc += 2.5 * v[1];
            acc -= 0.7;
            acc *= 4.0 / (v[0] + 5.0);
            acc /= 1.2 + v[1] * v[1];
            -acc + 1.5 / v[0] - v[1] / 2.0
        },
        x,
    );
    let (fd_g, fd_h) = fd_grad_and_hessian(&f_f64, x, 1e-4);
    assert!((vd - f_f64(x)).abs() < 1e-14);
    assert!((vj - f_f64(x)).abs() < 1e-14);
    assert!(max_abs_diff_vec(&gd, &gj) < 1e-14);
    assert!(max_abs_diff_vec(&gd, &fd_g) < 1e-10);
    assert!(max_rel_diff_mat(&hj, &fd_h) < 1e-9);
}

#[test]
fn two_body_gravity_first_and_second_derivatives() {
    let r = [1.15, -0.62, 0.37];
    let mu = GM_SUN;

    let (a_ad, jac_ad, tens_ad) = point_mass_force_tensor_ad(mu, r);

    // Also verify via Dual<3> jacobian.
    let (a_dual, jac_dual) = jacobian(
        |p: [Dual<3>; 3]| {
            let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            let inv_r3 = (r2 * r2.sqrt()).recip();
            let s = (-mu) * inv_r3;
            [p[0] * s, p[1] * s, p[2] * s]
        },
        r,
    );

    // Exact closed-form A_{ij} and T_{ijk}.
    let d2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let d = d2.sqrt();
    let d5 = d2 * d2 * d;
    let d7 = d5 * d2;

    for i in 0..3 {
        assert!((a_ad[i] - a_dual[i]).abs() < 1e-15);
        assert!((a_ad[i] - (-mu * r[i] / (d2 * d))).abs() < 1e-15);

        let f_comp = |p: [f64; 3]| -> f64 {
            let rn2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
            -mu * p[i] / (rn2 * rn2.sqrt())
        };
        let (fd_g, fd_h) = fd_grad_and_hessian(&f_comp, r, 1e-4);

        for j in 0..3 {
            let delta_ij = if i == j { 1.0 } else { 0.0 };
            let a_exact = (mu / d5) * (3.0 * r[i] * r[j] - d2 * delta_ij);
            assert!((jac_ad[i][j] - a_exact).abs() < 1e-15);
            assert!((jac_dual[i][j] - a_exact).abs() < 1e-15);
            assert!(
                (jac_ad[i][j] - fd_g[j]).abs() < 1e-11,
                "da_{i}/dr_{j}: ad={} fd={}",
                jac_ad[i][j],
                fd_g[j]
            );

            for k in 0..3 {
                let delta_ik = if i == k { 1.0 } else { 0.0 };
                let delta_jk = if j == k { 1.0 } else { 0.0 };
                let t_exact = (3.0 * mu / d7)
                    * (d2 * (delta_ij * r[k] + delta_ik * r[j] + delta_jk * r[i])
                        - 5.0 * r[i] * r[j] * r[k]);
                assert!(
                    (tens_ad[i][j][k] - t_exact).abs() < 1e-14,
                    "T_{i}{j}{k}: ad={} exact={}",
                    tens_ad[i][j][k],
                    t_exact
                );
                assert!(
                    (tens_ad[i][j][k] - fd_h[j][k]).abs() < 1e-10,
                    "T_{i}{j}{k}: ad={} fd={}",
                    tens_ad[i][j][k],
                    fd_h[j][k]
                );
            }
        }
    }
}

#[test]
fn kepler_equation_derivatives_via_newton_ad() {
    // Solve M = E - e * sin(E) for E(M, e) by Newton-Raphson in Dual<2>, Jet2<2>, and f64.
    let solve_f64 = |x: [f64; 2]| -> f64 {
        let (m, e) = (x[0], x[1]);
        let mut ea = m + e * m.sin();
        for _ in 0..12 {
            let (s, c) = ea.sin_cos();
            ea -= (ea - e * s - m) / (1.0 - e * c);
        }
        ea
    };

    let x = [1.23, 0.65];

    let (e_dual, g_dual) = grad(
        |v: [Dual<2>; 2]| {
            let (m, e) = (v[0], v[1]);
            let mut ea = m + e * m.sin();
            for _ in 0..12 {
                let (s, c) = ea.sin_cos();
                ea -= (ea - e * s - m) / (1.0 - e * c);
            }
            ea
        },
        x,
    );

    let (e_jet, g_jet, h_jet) = hessian(
        |v: [Jet2<2>; 2]| {
            let (m, e) = (v[0], v[1]);
            let mut ea = m + e * m.sin();
            for _ in 0..12 {
                let (s, c) = ea.sin_cos();
                ea -= (ea - e * s - m) / (1.0 - e * c);
            }
            ea
        },
        x,
    );

    let e0 = solve_f64(x);
    let (fd_g, fd_h) = fd_grad_and_hessian(&solve_f64, x, 1e-4);

    // Also verify against exact implicit derivatives of M = E - e sin(E):
    // denom = 1 - e cos(E)
    // dE/dM = 1/denom, dE/de = sin(E)/denom
    // d^2E/dM^2 = -e sin(E) / denom^3
    let (s, c) = e0.sin_cos();
    let e_val = x[1];
    let denom = 1.0 - e_val * c;
    let de_dm = 1.0 / denom;
    let de_de = s / denom;
    let d2e_dm2 = -e_val * s / denom.powi(3);
    let d2e_dmde = (c - e_val) / denom.powi(3);
    let d2e_de2 = s * (2.0 * c - e_val * (1.0 + c * c)) / denom.powi(3);

    assert!((e_dual - e0).abs() < 1e-14);
    assert!((e_jet - e0).abs() < 1e-14);
    assert!((g_dual[0] - de_dm).abs() < 1e-13);
    assert!((g_dual[1] - de_de).abs() < 1e-13);
    assert!((h_jet[0][0] - d2e_dm2).abs() < 1e-12);
    assert!((h_jet[0][1] - d2e_dmde).abs() < 1e-12);
    assert!((h_jet[1][0] - d2e_dmde).abs() < 1e-12);
    assert!((h_jet[1][1] - d2e_de2).abs() < 1e-12);

    assert!(max_abs_diff_vec(&g_jet, &fd_g) < 1e-10);
    assert!(max_rel_diff_mat(&h_jet, &fd_h) < 1e-9);
}

#[test]
fn sky_plane_ra_dec_derivatives_match_finite_differences() {
    let cases = [
        [1.2, 0.7, 0.45],
        [-0.85, 1.4, -0.62],
        [-1.1, -0.9, 0.3],
        [0.4, -1.6, -0.8],
    ];

    for rho in cases {
        let ra_f64 = |p: [f64; 3]| p[1].atan2(p[0]);
        let dec_f64 = |p: [f64; 3]| p[2].atan2(p[0].hypot(p[1]));

        let (vals, jac, tens) = vector_hessian(
            |p: [Jet2<3>; 3]| {
                let ra = p[1].atan2(p[0]);
                let dec = p[2].atan2(p[0].hypot(p[1]));
                [ra, dec]
            },
            rho,
        );

        let (vals_d, jac_d) = jacobian(
            |p: [Dual<3>; 3]| {
                let ra = p[1].atan2(p[0]);
                let dec = p[2].atan2(p[0].hypot(p[1]));
                [ra, dec]
            },
            rho,
        );

        let (fd_g_ra, fd_h_ra) = fd_grad_and_hessian(&ra_f64, rho, 1e-4);
        let (fd_g_dec, fd_h_dec) = fd_grad_and_hessian(&dec_f64, rho, 1e-4);

        assert!((vals[0] - ra_f64(rho)).abs() < 1e-15);
        assert!((vals[1] - dec_f64(rho)).abs() < 1e-15);
        assert!((vals_d[0] - vals[0]).abs() < 1e-15);
        assert!((vals_d[1] - vals[1]).abs() < 1e-15);

        assert!(max_abs_diff_vec(&jac[0], &jac_d[0]) < 1e-15);
        assert!(max_abs_diff_vec(&jac[1], &jac_d[1]) < 1e-15);
        assert!(max_abs_diff_vec(&jac[0], &fd_g_ra) < 1e-10);
        assert!(max_abs_diff_vec(&jac[1], &fd_g_dec) < 1e-10);
        assert!(
            max_rel_diff_mat(&tens[0], &fd_h_ra) < 1e-9,
            "RA hess mismatch for {rho:?}"
        );
        assert!(
            max_rel_diff_mat(&tens[1], &fd_h_dec) < 1e-9,
            "Dec hess mismatch for {rho:?}"
        );
    }
}
