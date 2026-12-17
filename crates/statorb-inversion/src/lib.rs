//! Statistical & Bayesian orbit inversion:
//! Two-point BVP solvers, Levenberg-Marquardt differential correction,
//! parallel Statistical Ranging (MC, Stepwise, MCMC, Random-Walk),
//! Volume of Variation (VoV), Virtual Observation MCMC (VOMCMC),
//! Covariance/Observation sampling, Simplex, MCMC asteroid mass estimation, and linking.

#![forbid(unsafe_code)]

pub mod bplane;
pub mod joint_mass;
pub mod linking;
pub mod lsq;
pub mod lsq_extended;
pub mod mass;
pub mod radar;
pub mod ranging;
pub mod smc;
pub mod survey_link;
pub mod twopoint;
pub mod variation;

use serde::{Deserialize, Serialize};
use statorb_core::{CartesianElements, Epoch, Mat6, Orbit};

/// Weighted sample orbit produced by statistical ranging / MCMC / VoV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleOrbit {
    pub orbit: Orbit,
    pub chi2: f64,
    pub weight: f64,
    pub rho1_au: f64,
    pub rho2_au: f64,
}

/// Result of a Bayesian/statistical orbit inversion (posterior ensemble).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbitEnsemble {
    pub designation: String,
    pub epoch: Epoch,
    pub samples: Vec<SampleOrbit>,
    pub best_chi2: f64,
    pub n_trials: usize,
    pub acceptance_rate: f64,
}

/// Result of deterministic differential correction (least squares).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeastSquaresResult {
    pub state: CartesianElements,
    pub epoch: Epoch,
    pub covariance: Mat6,
    pub chi2: f64,
    pub reduced_chi2: f64,
    pub rms_arcsec: f64,
    pub residuals_ra_arcsec: Vec<f64>,
    pub residuals_dec_arcsec: Vec<f64>,
    pub active_mask: Vec<bool>,
    pub iterations: usize,
    pub converged: bool,
}
