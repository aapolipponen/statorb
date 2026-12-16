//! Compact, stack-allocated 3D and 6D linear algebra + general dense matrix utilities
//! (LU, Cholesky, SVD/eigensolver, matrix inversion) for zero-dependency astrodynamics.

use crate::error::{Result, StatOrbError};
use serde::{Deserialize, Serialize};
use std::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// 3D vector in double precision.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec3(pub [f64; 3]);

impl Vec3 {
    pub const ZERO: Self = Self([0.0, 0.0, 0.0]);
    pub const X: Self = Self([1.0, 0.0, 0.0]);
    pub const Y: Self = Self([0.0, 1.0, 0.0]);
    pub const Z: Self = Self([0.0, 0.0, 1.0]);

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self([x, y, z])
    }

    #[inline]
    pub fn x(self) -> f64 {
        self.0[0]
    }
    #[inline]
    pub fn y(self) -> f64 {
        self.0[1]
    }
    #[inline]
    pub fn z(self) -> f64 {
        self.0[2]
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.0[0] * other.0[0] + self.0[1] * other.0[1] + self.0[2] * other.0[2]
    }

    #[inline]
    pub fn cross(self, other: Self) -> Self {
        Self([
            self.0[1] * other.0[2] - self.0[2] * other.0[1],
            self.0[2] * other.0[0] - self.0[0] * other.0[2],
            self.0[0] * other.0[1] - self.0[1] * other.0[0],
        ])
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Result<Self> {
        let n = self.norm();
        if n == 0.0 || !n.is_finite() {
            return Err(StatOrbError::Singular(
                "cannot normalize zero or non-finite Vec3".into(),
            ));
        }
        Ok(self / n)
    }

    #[inline]
    pub fn as_array(self) -> [f64; 3] {
        self.0
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
        ])
    }
}
impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.0[0] += rhs.0[0];
        self.0[1] += rhs.0[1];
        self.0[2] += rhs.0[2];
    }
}
impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self([
            self.0[0] - rhs.0[0],
            self.0[1] - rhs.0[1],
            self.0[2] - rhs.0[2],
        ])
    }
}
impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.0[0] -= rhs.0[0];
        self.0[1] -= rhs.0[1];
        self.0[2] -= rhs.0[2];
    }
}
impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }
}
impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
}
impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        Vec3([self * v.0[0], self * v.0[1], self * v.0[2]])
    }
}
impl Div<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn div(self, s: f64) -> Self {
        Self([self.0[0] / s, self.0[1] / s, self.0[2] / s])
    }
}

/// 6D vector (e.g., Cartesian state [x, y, z, vx, vy, vz] or orbital elements).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Vec6(pub [f64; 6]);

impl Vec6 {
    pub const ZERO: Self = Self([0.0; 6]);

    #[inline]
    pub const fn new(data: [f64; 6]) -> Self {
        Self(data)
    }

    #[inline]
    pub fn from_pos_vel(pos: Vec3, vel: Vec3) -> Self {
        Self([pos.0[0], pos.0[1], pos.0[2], vel.0[0], vel.0[1], vel.0[2]])
    }

    #[inline]
    pub fn pos(self) -> Vec3 {
        Vec3([self.0[0], self.0[1], self.0[2]])
    }

    #[inline]
    pub fn vel(self) -> Vec3 {
        Vec3([self.0[3], self.0[4], self.0[5]])
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        (0..6).map(|i| self.0[i] * other.0[i]).sum()
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.dot(self).sqrt()
    }
}

/// 3x3 row-major matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mat3(pub [[f64; 3]; 3]);

impl Mat3 {
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    pub const ZERO: Self = Self([[0.0; 3]; 3]);

    #[inline]
    pub fn rot_x(angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Self([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])
    }

    #[inline]
    pub fn rot_y(angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Self([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    }

    #[inline]
    pub fn rot_z(angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Self([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    }

    #[inline]
    pub fn transpose(self) -> Self {
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = self.0[j][i];
            }
        }
        Self(out)
    }

    #[inline]
    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        Vec3([
            self.0[0][0] * v.0[0] + self.0[0][1] * v.0[1] + self.0[0][2] * v.0[2],
            self.0[1][0] * v.0[0] + self.0[1][1] * v.0[1] + self.0[1][2] * v.0[2],
            self.0[2][0] * v.0[0] + self.0[2][1] * v.0[1] + self.0[2][2] * v.0[2],
        ])
    }

    #[inline]
    pub fn mul_mat(self, rhs: Self) -> Self {
        let mut out = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                out[i][j] = self.0[i][0] * rhs.0[0][j]
                    + self.0[i][1] * rhs.0[1][j]
                    + self.0[i][2] * rhs.0[2][j];
            }
        }
        Self(out)
    }
}

/// 6x6 row-major matrix (Jacobians, state transition matrices, covariance matrices).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Mat6(pub [[f64; 6]; 6]);

impl Mat6 {
    pub const IDENTITY: Self = Self([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ]);

    pub const ZERO: Self = Self([[0.0; 6]; 6]);

    #[inline]
    pub fn transpose(self) -> Self {
        let mut out = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..6 {
                out[i][j] = self.0[j][i];
            }
        }
        Self(out)
    }

    #[inline]
    pub fn mul_vec(self, v: Vec6) -> Vec6 {
        let mut out = [0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                s += self.0[i][j] * v.0[j];
            }
            out[i] = s;
        }
        Vec6(out)
    }

    #[inline]
    pub fn mul_mat(self, rhs: Self) -> Self {
        let mut out = [[0.0; 6]; 6];
        for i in 0..6 {
            for k in 0..6 {
                let a = self.0[i][k];
                for j in 0..6 {
                    out[i][j] += a * rhs.0[k][j];
                }
            }
        }
        Self(out)
    }

    /// Solve A * x = b using Gaussian elimination with partial pivoting.
    pub fn solve(&self, b: Vec6) -> Result<Vec6> {
        let mut a = self.0;
        let mut rhs = b.0;
        for col in 0..6 {
            let mut pivot_row = col;
            let mut max_val = a[col][col].abs();
            for (row, r) in a.iter().enumerate().skip(col + 1) {
                if r[col].abs() > max_val {
                    max_val = r[col].abs();
                    pivot_row = row;
                }
            }
            if max_val < 1e-18 || !max_val.is_finite() {
                return Err(StatOrbError::Singular(
                    "singular 6x6 matrix in solve".into(),
                ));
            }
            if pivot_row != col {
                a.swap(col, pivot_row);
                rhs.swap(col, pivot_row);
            }
            let piv = a[col][col];
            for row in (col + 1)..6 {
                let factor = a[row][col] / piv;
                a[row][col] = 0.0;
                for k in (col + 1)..6 {
                    a[row][k] -= factor * a[col][k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        let mut x = [0.0; 6];
        for i in (0..6).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..6 {
                sum -= a[i][j] * x[j];
            }
            x[i] = sum / a[i][i];
        }
        Ok(Vec6(x))
    }

    /// Invert a 6x6 matrix using Gauss-Jordan elimination with partial pivoting.
    pub fn inverse(&self) -> Result<Self> {
        let mut a = self.0;
        let mut inv = Self::IDENTITY.0;
        for col in 0..6 {
            let mut pivot_row = col;
            let mut max_val = a[col][col].abs();
            for (row, r) in a.iter().enumerate().skip(col + 1) {
                if r[col].abs() > max_val {
                    max_val = r[col].abs();
                    pivot_row = row;
                }
            }
            if max_val < 1e-18 || !max_val.is_finite() {
                return Err(StatOrbError::Singular(
                    "singular 6x6 matrix in inverse".into(),
                ));
            }
            if pivot_row != col {
                a.swap(col, pivot_row);
                inv.swap(col, pivot_row);
            }
            let piv = a[col][col];
            for k in 0..6 {
                a[col][k] /= piv;
                inv[col][k] /= piv;
            }
            for row in 0..6 {
                if row != col {
                    let factor = a[row][col];
                    for k in 0..6 {
                        a[row][k] -= factor * a[col][k];
                        inv[row][k] -= factor * inv[col][k];
                    }
                }
            }
        }
        Ok(Self(inv))
    }

    /// Cholesky decomposition L such that self = L * L^T (for symmetric positive-definite matrices).
    pub fn cholesky(&self) -> Result<Self> {
        let mut l = [[0.0; 6]; 6];
        for i in 0..6 {
            for j in 0..=i {
                let mut sum = self.0[i][j];
                for k in 0..j {
                    sum -= l[i][k] * l[j][k];
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return Err(StatOrbError::Singular(
                            "matrix is not positive definite in cholesky".into(),
                        ));
                    }
                    l[i][j] = sum.sqrt();
                } else {
                    l[i][j] = sum / l[j][j];
                }
            }
        }
        Ok(Self(l))
    }

    /// Determinant via LU decomposition.
    pub fn determinant(&self) -> f64 {
        let mut a = self.0;
        let mut det = 1.0;
        for col in 0..6 {
            let mut pivot_row = col;
            let mut max_val = a[col][col].abs();
            for (row, r) in a.iter().enumerate().skip(col + 1) {
                if r[col].abs() > max_val {
                    max_val = r[col].abs();
                    pivot_row = row;
                }
            }
            if max_val < 1e-30 {
                return 0.0;
            }
            if pivot_row != col {
                a.swap(col, pivot_row);
                det = -det;
            }
            det *= a[col][col];
            for row in (col + 1)..6 {
                let factor = a[row][col] / a[col][col];
                for k in (col + 1)..6 {
                    a[row][k] -= factor * a[col][k];
                }
            }
        }
        det
    }
}

/// Dynamic dense N x N matrix for general parameter estimation (e.g., 6*K + M mass estimation).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatN {
    pub n: usize,
    pub data: Vec<f64>,
}

impl MatN {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            data: vec![0.0; n * n],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n);
        for i in 0..n {
            m.data[i * n + i] = 1.0;
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.n + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.n + c] = val;
    }

    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.n;
        if b.len() != n {
            return Err(StatOrbError::InvalidArgument(
                "dimension mismatch in MatN::solve".into(),
            ));
        }
        let mut a = self.data.clone();
        let mut rhs = b.to_vec();
        for col in 0..n {
            let mut pivot_row = col;
            let mut max_val = a[col * n + col].abs();
            for row in (col + 1)..n {
                let v = a[row * n + col].abs();
                if v > max_val {
                    max_val = v;
                    pivot_row = row;
                }
            }
            if max_val < 1e-18 || !max_val.is_finite() {
                return Err(StatOrbError::Singular("singular MatN in solve".into()));
            }
            if pivot_row != col {
                for k in 0..n {
                    a.swap(col * n + k, pivot_row * n + k);
                }
                rhs.swap(col, pivot_row);
            }
            let piv = a[col * n + col];
            for row in (col + 1)..n {
                let factor = a[row * n + col] / piv;
                a[row * n + col] = 0.0;
                for k in (col + 1)..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
        let mut x = vec![0.0; n];
        for i in (0..n).rev() {
            let mut sum = rhs[i];
            for j in (i + 1)..n {
                sum -= a[i * n + j] * x[j];
            }
            x[i] = sum / a[i * n + i];
        }
        Ok(x)
    }

    pub fn cholesky(&self) -> Result<Self> {
        let n = self.n;
        let mut l = Self::zeros(n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = self.get(i, j);
                for k in 0..j {
                    sum -= l.get(i, k) * l.get(j, k);
                }
                if i == j {
                    if sum <= 0.0 || !sum.is_finite() {
                        return Err(StatOrbError::Singular(
                            "MatN not positive definite in cholesky".into(),
                        ));
                    }
                    l.set(i, j, sum.sqrt());
                } else {
                    l.set(i, j, sum / l.get(j, j));
                }
            }
        }
        Ok(l)
    }
}
