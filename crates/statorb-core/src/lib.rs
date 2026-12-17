//! Core astrodynamics primitives: physical constants, time scales, linear algebra,
//! coordinate frames, orbital element transformations with exact Jacobians,
//! Kepler/Stumpff solvers, and dynamical/photometric analysis.

#![forbid(unsafe_code)]

pub mod ad;
pub mod analysis;
pub mod constants;
pub mod elements;
pub mod error;
pub mod linalg;
pub mod time;

pub use constants::*;
pub use elements::{
    CartesianElements, CometaryElements, DelaunayElements, ElementType, EquinoctialElements, Frame,
    KeplerianElements, Orbit, OrbitalElements, PoincareElements,
};
pub use error::{Result, StatOrbError};
pub use linalg::{Mat3, Mat6, MatN, Vec3, Vec6};
pub use time::{DeltaTTable, Epoch, TimeScale};
