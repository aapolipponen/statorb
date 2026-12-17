//! Forward-mode automatic differentiation: first-order [`Dual<N>`] and exact symmetric
//! second-order truncated Taylor polynomials [`Jet2<N>`].
//!
//! Pure, safe, stack-allocated, zero-allocation forward AD suitable for computing exact
//! analytical gradients, Jacobians, and Hessians of astrodynamical functions (gravitational
//! potentials/accelerations, Kepler's equation, sky-plane projections, etc.) to machine
//! precision without finite-difference truncation error.

#![forbid(unsafe_code)]

use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// First-order forward-mode dual number tracking a scalar value and its gradient with respect
/// to `N` independent variables: `val + sum_i grad[i] * eps_i` with `eps_i * eps_j = 0`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Dual<const N: usize> {
    pub val: f64,
    pub grad: [f64; N],
}

impl<const N: usize> Dual<N> {
    /// Constant value with zero gradient.
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self {
            val,
            grad: [0.0; N],
        }
    }

    /// Additive identity `0`.
    #[inline]
    pub const fn zero() -> Self {
        Self::constant(0.0)
    }

    /// Multiplicative identity `1`.
    #[inline]
    pub const fn one() -> Self {
        Self::constant(1.0)
    }

    /// Construct from an explicit value and gradient array.
    #[inline]
    pub const fn from_val_grad(val: f64, grad: [f64; N]) -> Self {
        Self { val, grad }
    }

    /// Independent variable `x[idx] = val` with unit partial `d(x[idx])/d(x[idx]) = 1`.
    ///
    /// If `idx >= N`, returns a constant with zero gradient.
    #[inline]
    pub fn variable(idx: usize, val: f64) -> Self {
        let mut grad = [0.0; N];
        if let Some(slot) = grad.get_mut(idx) {
            *slot = 1.0;
        }
        Self { val, grad }
    }

    /// Seed an array of `N` independent variables from `vals`.
    #[inline]
    pub fn variables(vals: [f64; N]) -> [Self; N] {
        std::array::from_fn(|i| Self::variable(i, vals[i]))
    }

    /// Apply the univariate chain rule `f(self)` given `val = f(self.val)` and `deriv = f'(self.val)`.
    #[inline]
    pub fn chain(self, val: f64, deriv: f64) -> Self {
        let mut grad = [0.0; N];
        for (g, &dg) in grad.iter_mut().zip(self.grad.iter()) {
            *g = deriv * dg;
        }
        Self { val, grad }
    }

    /// Square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        self.chain(s, 0.5 / s)
    }

    /// Reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        let inv = 1.0 / self.val;
        self.chain(inv, -(inv * inv))
    }

    /// Integer power `self^n`.
    #[inline]
    pub fn powi(self, n: i32) -> Self {
        match n {
            0 => Self::one(),
            1 => self,
            2 => self.chain(self.val * self.val, 2.0 * self.val),
            -1 => self.recip(),
            _ => {
                let nf = f64::from(n);
                let val = self.val.powi(n);
                let deriv = match n.checked_sub(1) {
                    Some(nm1) => nf * self.val.powi(nm1),
                    None => nf * self.val.powf(nf - 1.0),
                };
                self.chain(val, deriv)
            }
        }
    }

    /// Real power `self^p`.
    #[inline]
    pub fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::one();
        }
        let val = self.val.powf(p);
        let deriv = p * self.val.powf(p - 1.0);
        self.chain(val, deriv)
    }

    /// Sine `sin(self)`.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(s, c)
    }

    /// Cosine `cos(self)`.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(c, -s)
    }

    /// Simultaneous sine and cosine `(sin(self), cos(self))`.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.val.sin_cos();
        (self.chain(s, c), self.chain(c, -s))
    }

    /// Tangent `tan(self)`.
    #[inline]
    pub fn tan(self) -> Self {
        let (s, c) = self.val.sin_cos();
        let inv_c = 1.0 / c;
        self.chain(s * inv_c, inv_c * inv_c)
    }

    /// Inverse sine `asin(self)`.
    #[inline]
    pub fn asin(self) -> Self {
        let val = self.val.asin();
        let deriv = 1.0 / (1.0 - self.val * self.val).sqrt();
        self.chain(val, deriv)
    }

    /// Inverse cosine `acos(self)`.
    #[inline]
    pub fn acos(self) -> Self {
        let val = self.val.acos();
        let deriv = -1.0 / (1.0 - self.val * self.val).sqrt();
        self.chain(val, deriv)
    }

    /// Inverse tangent `atan(self)`.
    #[inline]
    pub fn atan(self) -> Self {
        let val = self.val.atan();
        let deriv = 1.0 / (1.0 + self.val * self.val);
        self.chain(val, deriv)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` (i.e., `atan2(y, x)`).
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let val = self.val.atan2(x.val);
        let r2 = x.val * x.val + self.val * self.val;
        let fy = x.val / r2;
        let fx = -self.val / r2;
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = fy * self.grad[i] + fx * x.grad[i];
        }
        Self { val, grad }
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        self.chain(self.val.ln(), 1.0 / self.val)
    }

    /// Exponential `exp(self)`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        self.chain(e, e)
    }

    /// Absolute value `|self|`.
    #[inline]
    pub fn abs(self) -> Self {
        let deriv = if self.val > 0.0 {
            1.0
        } else if self.val < 0.0 {
            -1.0
        } else {
            0.0
        };
        self.chain(self.val.abs(), deriv)
    }

    /// Euclidean norm `hypot(self, other) = sqrt(self^2 + other^2)` without spurious overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let h = self.val.hypot(other.val);
        if h == 0.0 {
            return Self::zero();
        }
        let c = self.val / h;
        let s = other.val / h;
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = c * self.grad[i] + s * other.grad[i];
        }
        Self { val: h, grad }
    }
}

impl<const N: usize> Default for Dual<N> {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl<const N: usize> From<f64> for Dual<N> {
    #[inline]
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

impl<const N: usize> Neg for Dual<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut grad = [0.0; N];
        for (g, &s) in grad.iter_mut().zip(self.grad.iter()) {
            *g = -s;
        }
        Self {
            val: -self.val,
            grad,
        }
    }
}

impl<const N: usize> Add for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] + rhs.grad[i];
        }
        Self {
            val: self.val + rhs.val,
            grad,
        }
    }
}

impl<const N: usize> Add<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            val: self.val + rhs,
            grad: self.grad,
        }
    }
}

impl<const N: usize> Add<Dual<N>> for f64 {
    type Output = Dual<N>;
    #[inline]
    fn add(self, rhs: Dual<N>) -> Dual<N> {
        Dual {
            val: self + rhs.val,
            grad: rhs.grad,
        }
    }
}

impl<const N: usize> AddAssign for Dual<N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        for (g, &r) in self.grad.iter_mut().zip(rhs.grad.iter()) {
            *g += r;
        }
    }
}

impl<const N: usize> AddAssign<f64> for Dual<N> {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl<const N: usize> Sub for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] - rhs.grad[i];
        }
        Self {
            val: self.val - rhs.val,
            grad,
        }
    }
}

impl<const N: usize> Sub<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self {
            val: self.val - rhs,
            grad: self.grad,
        }
    }
}

impl<const N: usize> Sub<Dual<N>> for f64 {
    type Output = Dual<N>;
    #[inline]
    fn sub(self, rhs: Dual<N>) -> Dual<N> {
        let mut grad = [0.0; N];
        for (g, &r) in grad.iter_mut().zip(rhs.grad.iter()) {
            *g = -r;
        }
        Dual {
            val: self - rhs.val,
            grad,
        }
    }
}

impl<const N: usize> SubAssign for Dual<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        for (g, &r) in self.grad.iter_mut().zip(rhs.grad.iter()) {
            *g -= r;
        }
    }
}

impl<const N: usize> SubAssign<f64> for Dual<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl<const N: usize> Mul for Dual<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] * rhs.val + self.val * rhs.grad[i];
        }
        Self {
            val: self.val * rhs.val,
            grad,
        }
    }
}

impl<const N: usize> Mul<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        let mut grad = [0.0; N];
        for (g, &s) in grad.iter_mut().zip(self.grad.iter()) {
            *g = s * rhs;
        }
        Self {
            val: self.val * rhs,
            grad,
        }
    }
}

impl<const N: usize> Mul<Dual<N>> for f64 {
    type Output = Dual<N>;
    #[inline]
    fn mul(self, rhs: Dual<N>) -> Dual<N> {
        rhs * self
    }
}

impl<const N: usize> MulAssign for Dual<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<const N: usize> MulAssign<f64> for Dual<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        for g in &mut self.grad {
            *g *= rhs;
        }
    }
}

impl<const N: usize> Div for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let inv = 1.0 / rhs.val;
        let q = self.val * inv;
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = (self.grad[i] - q * rhs.grad[i]) * inv;
        }
        Self { val: q, grad }
    }
}

impl<const N: usize> Div<f64> for Dual<N> {
    type Output = Self;
    #[inline]
    fn div(self, rhs: f64) -> Self {
        let inv = 1.0 / rhs;
        self * inv
    }
}

impl<const N: usize> Div<Dual<N>> for f64 {
    type Output = Dual<N>;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Dual<N>) -> Dual<N> {
        self * rhs.recip()
    }
}

impl<const N: usize> DivAssign for Dual<N> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<const N: usize> DivAssign<f64> for Dual<N> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        let inv = 1.0 / rhs;
        *self *= inv;
    }
}

/// Exact symmetric second-order truncated Taylor polynomial (2-jet) tracking value,
/// gradient `grad[i] = df / dx_i`, and symmetric Hessian `hess[i][j] = d^2 f / (dx_i dx_j)`
/// with respect to `N` independent variables.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct Jet2<const N: usize> {
    pub val: f64,
    pub grad: [f64; N],
    pub hess: [[f64; N]; N],
}

impl<const N: usize> Jet2<N> {
    /// Constant value with zero gradient and zero Hessian.
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self {
            val,
            grad: [0.0; N],
            hess: [[0.0; N]; N],
        }
    }

    /// Additive identity `0`.
    #[inline]
    pub const fn zero() -> Self {
        Self::constant(0.0)
    }

    /// Multiplicative identity `1`.
    #[inline]
    pub const fn one() -> Self {
        Self::constant(1.0)
    }

    /// Construct from explicit value, gradient, and symmetric Hessian.
    #[inline]
    pub const fn from_parts(val: f64, grad: [f64; N], hess: [[f64; N]; N]) -> Self {
        Self { val, grad, hess }
    }

    /// Independent variable `x[idx] = val` with unit gradient in slot `idx` and zero Hessian.
    ///
    /// If `idx >= N`, returns a constant with zero derivatives.
    #[inline]
    pub fn variable(idx: usize, val: f64) -> Self {
        let mut grad = [0.0; N];
        if let Some(slot) = grad.get_mut(idx) {
            *slot = 1.0;
        }
        Self {
            val,
            grad,
            hess: [[0.0; N]; N],
        }
    }

    /// Seed an array of `N` independent variables from `vals`.
    #[inline]
    pub fn variables(vals: [f64; N]) -> [Self; N] {
        std::array::from_fn(|i| Self::variable(i, vals[i]))
    }

    /// Apply the second-order univariate chain rule (Faà di Bruno's formula):
    /// `g_i = d1 * u_i`, `H_ij = d1 * u_ij + d2 * u_i * u_j`.
    #[inline]
    pub fn chain(self, val: f64, d1: f64, d2: f64) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = d1 * self.grad[i];
        }
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            let ui = self.grad[i];
            for j in i..N {
                let h = d1 * self.hess[i][j] + d2 * ui * self.grad[j];
                hess[i][j] = h;
                hess[j][i] = h;
            }
        }
        Self { val, grad, hess }
    }

    /// Square root `sqrt(self)`.
    #[inline]
    pub fn sqrt(self) -> Self {
        let s = self.val.sqrt();
        let d1 = 0.5 / s;
        let d2 = -0.5 * d1 / self.val;
        self.chain(s, d1, d2)
    }

    /// Reciprocal `1 / self`.
    #[inline]
    pub fn recip(self) -> Self {
        let inv = 1.0 / self.val;
        let inv2 = inv * inv;
        self.chain(inv, -inv2, 2.0 * inv2 * inv)
    }

    /// Integer power `self^n`.
    #[inline]
    pub fn powi(self, n: i32) -> Self {
        match n {
            0 => Self::one(),
            1 => self,
            2 => self.chain(self.val * self.val, 2.0 * self.val, 2.0),
            -1 => self.recip(),
            _ => {
                let nf = f64::from(n);
                let val = self.val.powi(n);
                let d1 = match n.checked_sub(1) {
                    Some(nm1) => nf * self.val.powi(nm1),
                    None => nf * self.val.powf(nf - 1.0),
                };
                let d2 = match n.checked_sub(2) {
                    Some(nm2) => nf * (nf - 1.0) * self.val.powi(nm2),
                    None => nf * (nf - 1.0) * self.val.powf(nf - 2.0),
                };
                self.chain(val, d1, d2)
            }
        }
    }

    /// Real power `self^p`.
    #[inline]
    pub fn powf(self, p: f64) -> Self {
        if p == 0.0 {
            return Self::one();
        }
        let val = self.val.powf(p);
        let d1 = p * self.val.powf(p - 1.0);
        let d2 = p * (p - 1.0) * self.val.powf(p - 2.0);
        self.chain(val, d1, d2)
    }

    /// Sine `sin(self)`.
    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(s, c, -s)
    }

    /// Cosine `cos(self)`.
    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.val.sin_cos();
        self.chain(c, -s, -c)
    }

    /// Simultaneous sine and cosine `(sin(self), cos(self))`.
    #[inline]
    pub fn sin_cos(self) -> (Self, Self) {
        let (s, c) = self.val.sin_cos();
        (self.chain(s, c, -s), self.chain(c, -s, -c))
    }

    /// Tangent `tan(self)`.
    #[inline]
    pub fn tan(self) -> Self {
        let (s, c) = self.val.sin_cos();
        let inv_c = 1.0 / c;
        let t = s * inv_c;
        let sec2 = inv_c * inv_c;
        self.chain(t, sec2, 2.0 * t * sec2)
    }

    /// Inverse sine `asin(self)`.
    #[inline]
    pub fn asin(self) -> Self {
        let val = self.val.asin();
        let d = 1.0 - self.val * self.val;
        let inv_s = 1.0 / d.sqrt();
        let d2 = self.val * inv_s / d;
        self.chain(val, inv_s, d2)
    }

    /// Inverse cosine `acos(self)`.
    #[inline]
    pub fn acos(self) -> Self {
        let val = self.val.acos();
        let d = 1.0 - self.val * self.val;
        let inv_s = 1.0 / d.sqrt();
        let d2 = -self.val * inv_s / d;
        self.chain(val, -inv_s, d2)
    }

    /// Inverse tangent `atan(self)`.
    #[inline]
    pub fn atan(self) -> Self {
        let val = self.val.atan();
        let inv_d = 1.0 / (1.0 + self.val * self.val);
        let d2 = -2.0 * self.val * inv_d * inv_d;
        self.chain(val, inv_d, d2)
    }

    /// Four-quadrant inverse tangent `atan2(self, x)` (i.e., `atan2(y, x)`).
    #[inline]
    pub fn atan2(self, x: Self) -> Self {
        let y = self;
        let val = y.val.atan2(x.val);
        let r2 = x.val * x.val + y.val * y.val;
        let inv_r2 = 1.0 / r2;
        let inv_r4 = inv_r2 * inv_r2;
        let fy = x.val * inv_r2;
        let fx = -y.val * inv_r2;
        let fyy = -2.0 * x.val * y.val * inv_r4;
        let fxx = -fyy;
        let fxy = (y.val * y.val - x.val * x.val) * inv_r4;

        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = fy * y.grad[i] + fx * x.grad[i];
        }
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            for j in i..N {
                let h = fy * y.hess[i][j]
                    + fx * x.hess[i][j]
                    + fyy * y.grad[i] * y.grad[j]
                    + fxx * x.grad[i] * x.grad[j]
                    + fxy * (x.grad[i] * y.grad[j] + y.grad[i] * x.grad[j]);
                hess[i][j] = h;
                hess[j][i] = h;
            }
        }
        Self { val, grad, hess }
    }

    /// Natural logarithm `ln(self)`.
    #[inline]
    pub fn ln(self) -> Self {
        let inv = 1.0 / self.val;
        self.chain(self.val.ln(), inv, -(inv * inv))
    }

    /// Exponential `exp(self)`.
    #[inline]
    pub fn exp(self) -> Self {
        let e = self.val.exp();
        self.chain(e, e, e)
    }

    /// Absolute value `|self|`.
    #[inline]
    pub fn abs(self) -> Self {
        let d1 = if self.val > 0.0 {
            1.0
        } else if self.val < 0.0 {
            -1.0
        } else {
            0.0
        };
        self.chain(self.val.abs(), d1, 0.0)
    }

    /// Euclidean norm `hypot(self, other) = sqrt(self^2 + other^2)` without spurious overflow.
    #[inline]
    pub fn hypot(self, other: Self) -> Self {
        let h = self.val.hypot(other.val);
        if h == 0.0 {
            return Self::zero();
        }
        let c = self.val / h;
        let s = other.val / h;
        let inv_h = 1.0 / h;
        let mut grad = [0.0; N];
        let mut q = [0.0; N];
        for i in 0..N {
            grad[i] = c * self.grad[i] + s * other.grad[i];
            q[i] = s * self.grad[i] - c * other.grad[i];
        }
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            for j in i..N {
                let hij = c * self.hess[i][j] + s * other.hess[i][j] + q[i] * q[j] * inv_h;
                hess[i][j] = hij;
                hess[j][i] = hij;
            }
        }
        Self { val: h, grad, hess }
    }
}

impl<const N: usize> Default for Jet2<N> {
    #[inline]
    fn default() -> Self {
        Self::zero()
    }
}

impl<const N: usize> From<f64> for Jet2<N> {
    #[inline]
    fn from(val: f64) -> Self {
        Self::constant(val)
    }
}

impl<const N: usize> Neg for Jet2<N> {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        let mut grad = [0.0; N];
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            grad[i] = -self.grad[i];
            for j in 0..N {
                hess[i][j] = -self.hess[i][j];
            }
        }
        Self {
            val: -self.val,
            grad,
            hess,
        }
    }
}

impl<const N: usize> Add for Jet2<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            grad[i] = self.grad[i] + rhs.grad[i];
            for j in 0..N {
                hess[i][j] = self.hess[i][j] + rhs.hess[i][j];
            }
        }
        Self {
            val: self.val + rhs.val,
            grad,
            hess,
        }
    }
}

impl<const N: usize> Add<f64> for Jet2<N> {
    type Output = Self;
    #[inline]
    fn add(self, rhs: f64) -> Self {
        Self {
            val: self.val + rhs,
            grad: self.grad,
            hess: self.hess,
        }
    }
}

impl<const N: usize> Add<Jet2<N>> for f64 {
    type Output = Jet2<N>;
    #[inline]
    fn add(self, rhs: Jet2<N>) -> Jet2<N> {
        Jet2 {
            val: self + rhs.val,
            grad: rhs.grad,
            hess: rhs.hess,
        }
    }
}

impl<const N: usize> AddAssign for Jet2<N> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.val += rhs.val;
        for i in 0..N {
            self.grad[i] += rhs.grad[i];
            for j in 0..N {
                self.hess[i][j] += rhs.hess[i][j];
            }
        }
    }
}

impl<const N: usize> AddAssign<f64> for Jet2<N> {
    #[inline]
    fn add_assign(&mut self, rhs: f64) {
        self.val += rhs;
    }
}

impl<const N: usize> Sub for Jet2<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            grad[i] = self.grad[i] - rhs.grad[i];
            for j in 0..N {
                hess[i][j] = self.hess[i][j] - rhs.hess[i][j];
            }
        }
        Self {
            val: self.val - rhs.val,
            grad,
            hess,
        }
    }
}

impl<const N: usize> Sub<f64> for Jet2<N> {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: f64) -> Self {
        Self {
            val: self.val - rhs,
            grad: self.grad,
            hess: self.hess,
        }
    }
}

impl<const N: usize> Sub<Jet2<N>> for f64 {
    type Output = Jet2<N>;
    #[inline]
    fn sub(self, rhs: Jet2<N>) -> Jet2<N> {
        let mut grad = [0.0; N];
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            grad[i] = -rhs.grad[i];
            for j in 0..N {
                hess[i][j] = -rhs.hess[i][j];
            }
        }
        Jet2 {
            val: self - rhs.val,
            grad,
            hess,
        }
    }
}

impl<const N: usize> SubAssign for Jet2<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.val -= rhs.val;
        for i in 0..N {
            self.grad[i] -= rhs.grad[i];
            for j in 0..N {
                self.hess[i][j] -= rhs.hess[i][j];
            }
        }
    }
}

impl<const N: usize> SubAssign<f64> for Jet2<N> {
    #[inline]
    fn sub_assign(&mut self, rhs: f64) {
        self.val -= rhs;
    }
}

impl<const N: usize> Mul for Jet2<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let mut grad = [0.0; N];
        for i in 0..N {
            grad[i] = self.grad[i] * rhs.val + self.val * rhs.grad[i];
        }
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            for j in i..N {
                let h = self.hess[i][j] * rhs.val
                    + self.grad[i] * rhs.grad[j]
                    + self.grad[j] * rhs.grad[i]
                    + self.val * rhs.hess[i][j];
                hess[i][j] = h;
                hess[j][i] = h;
            }
        }
        Self {
            val: self.val * rhs.val,
            grad,
            hess,
        }
    }
}

impl<const N: usize> Mul<f64> for Jet2<N> {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        let mut grad = [0.0; N];
        let mut hess = [[0.0; N]; N];
        for i in 0..N {
            grad[i] = self.grad[i] * rhs;
            for j in 0..N {
                hess[i][j] = self.hess[i][j] * rhs;
            }
        }
        Self {
            val: self.val * rhs,
            grad,
            hess,
        }
    }
}

impl<const N: usize> Mul<Jet2<N>> for f64 {
    type Output = Jet2<N>;
    #[inline]
    fn mul(self, rhs: Jet2<N>) -> Jet2<N> {
        rhs * self
    }
}

impl<const N: usize> MulAssign for Jet2<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl<const N: usize> MulAssign<f64> for Jet2<N> {
    #[inline]
    fn mul_assign(&mut self, rhs: f64) {
        self.val *= rhs;
        for i in 0..N {
            self.grad[i] *= rhs;
            for h in &mut self.hess[i] {
                *h *= rhs;
            }
        }
    }
}

impl<const N: usize> Div for Jet2<N> {
    type Output = Self;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl<const N: usize> Div<f64> for Jet2<N> {
    type Output = Self;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: f64) -> Self {
        let inv = 1.0 / rhs;
        self * inv
    }
}

impl<const N: usize> Div<Jet2<N>> for f64 {
    type Output = Jet2<N>;
    #[inline]
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Jet2<N>) -> Jet2<N> {
        self * rhs.recip()
    }
}

impl<const N: usize> DivAssign for Jet2<N> {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl<const N: usize> DivAssign<f64> for Jet2<N> {
    #[inline]
    fn div_assign(&mut self, rhs: f64) {
        let inv = 1.0 / rhs;
        *self *= inv;
    }
}

/// Evaluate a scalar function `f: R^N -> R` and its exact first-order gradient at `x`.
#[inline]
pub fn grad<const N: usize, F: Fn([Dual<N>; N]) -> Dual<N>>(f: F, x: [f64; N]) -> (f64, [f64; N]) {
    let out = f(Dual::variables(x));
    (out.val, out.grad)
}

/// Evaluate a scalar function `f: R^N -> R`, its exact gradient, and its exact symmetric
/// Hessian `H[i][j] = d^2 f / (dx_i dx_j)` at `x`.
#[inline]
pub fn hessian<const N: usize, F: Fn([Jet2<N>; N]) -> Jet2<N>>(
    f: F,
    x: [f64; N],
) -> (f64, [f64; N], [[f64; N]; N]) {
    let out = f(Jet2::variables(x));
    (out.val, out.grad, out.hess)
}

/// Evaluate a vector function `f: R^N -> R^M` and its exact `M x N` Jacobian
/// `J[i][j] = df_i / dx_j` at `x`.
#[inline]
pub fn jacobian<const N: usize, const M: usize, F: Fn([Dual<N>; N]) -> [Dual<N>; M]>(
    f: F,
    x: [f64; N],
) -> ([f64; M], [[f64; N]; M]) {
    let out = f(Dual::variables(x));
    let vals = std::array::from_fn(|i| out[i].val);
    let jac = std::array::from_fn(|i| out[i].grad);
    (vals, jac)
}

/// Evaluate a vector function `f: R^N -> R^M`, its `M x N` Jacobian, and its `M x N x N`
/// second-derivative tensor `T[i][j][k] = d^2 f_i / (dx_j dx_k)` at `x`.
#[allow(clippy::type_complexity)]
#[inline]
pub fn vector_hessian<const N: usize, const M: usize, F: Fn([Jet2<N>; N]) -> [Jet2<N>; M]>(
    f: F,
    x: [f64; N],
) -> ([f64; M], [[f64; N]; M], [[[f64; N]; N]; M]) {
    let out = f(Jet2::variables(x));
    let vals = std::array::from_fn(|i| out[i].val);
    let jac = std::array::from_fn(|i| out[i].grad);
    let tens = std::array::from_fn(|i| out[i].hess);
    (vals, jac, tens)
}

/// Compute point-mass gravitational acceleration `a(d) = -mu * d / |d|^3`, its 3x3 Jacobian
/// `da_i / dd_j`, and its 3x3x3 second-order tensor `d^2 a_i / (dd_j dd_k)` via [`Jet2<3>`].
#[allow(clippy::type_complexity)]
pub fn point_mass_force_tensor_ad(
    mu: f64,
    d: [f64; 3],
) -> ([f64; 3], [[f64; 3]; 3], [[[f64; 3]; 3]; 3]) {
    vector_hessian(
        |r| {
            let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
            let inv_r3 = r2.powf(-1.5);
            let s = (-mu) * inv_r3;
            [r[0] * s, r[1] * s, r[2] * s]
        },
        d,
    )
}
