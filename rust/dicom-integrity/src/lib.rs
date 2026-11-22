//! Integrity vocabulary for future image-content hashing.
#![deny(missing_docs)]
/// Errors encountered while validating integrity inputs.
#[derive(Debug, thiserror::Error)]
pub enum IntegrityError {
    /// An object cannot be used as an integrity input.
    #[error("invalid integrity input: {reason}")]
    InvalidInput {
        /// Explanation of the invalid input.
        reason: String,
    },
}
/// Supported content hash algorithms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HashAlgorithm {
    /// SHA-256.
    Sha256,
    /// BLAKE3.
    Blake3,
}
impl HashAlgorithm {
    /// Return the stable lowercase algorithm name.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Sha256 => "sha256",
            Self::Blake3 => "blake3",
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names() {
        assert_eq!(HashAlgorithm::Sha256.name(), "sha256");
        assert_eq!(HashAlgorithm::Blake3.name(), "blake3");
    }
}
