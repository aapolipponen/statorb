use thiserror::Error;

/// Unified error type across the `statorb` workspace.
#[derive(Debug, Error)]
pub enum StatOrbError {
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("numerical convergence failure: {0}")]
    ConvergenceFailure(String),

    #[error("singular matrix or degenerate geometry: {0}")]
    Singular(String),

    #[error("ephemeris error: {0}")]
    Ephemeris(String),

    #[error("observatory not found: {0}")]
    UnknownObservatory(String),

    #[error("parse error: {0}")]
    Parse(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("insufficient data: {0}")]
    InsufficientData(String),

    #[error("not implemented: {0}")]
    NotImplemented(String),
}

pub type Result<T> = std::result::Result<T, StatOrbError>;
