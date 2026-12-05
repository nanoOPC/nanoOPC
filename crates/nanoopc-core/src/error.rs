use thiserror::Error;

#[derive(Debug, Error)]
pub enum NanoOpcError {
    #[error("layout I/O error: {0}")]
    Layout(#[from] layouttk::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("invalid geometry: {0}")]
    InvalidGeometry(String),

    #[error("solver error: {0}")]
    Solver(String),

    #[error("cancelled by caller")]
    Cancelled,
}

pub type Result<T> = std::result::Result<T, NanoOpcError>;
