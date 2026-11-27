//! Reproducible systems benchmark primitives.
#![deny(missing_docs)]

use sha2::{Digest, Sha256};

/// Invalid statistics or failed hash self-tests.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum BenchError {
    /// Statistics require at least one sample.
    #[error("empty sample set")]
    Empty,
    /// Samples must be finite and percentiles in the closed interval zero to one.
    #[error("nonfinite sample or invalid percentile")]
    InvalidStatistic,
    /// A known-answer digest did not match.
    #[error("known-answer mismatch for {0}")]
    KnownAnswer(&'static str),
    /// The requested hashing algorithm is not supported.
    #[error("unsupported algorithm: {0}")]
    UnsupportedAlgorithm(String),
}

/// Percentile in [0, 1], linearly interpolated at `(len - 1) * percentile`.
pub fn percentile(values: &[f64], percentile: f64) -> Result<f64, BenchError> {
    if values.is_empty() {
        return Err(BenchError::Empty);
    }
    if !percentile.is_finite()
        || !(0.0..=1.0).contains(&percentile)
        || values.iter().any(|v| !v.is_finite())
    {
        return Err(BenchError::InvalidStatistic);
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let position = (sorted.len() - 1) as f64 * percentile;
    let lo = position.floor() as usize;
    let hi = position.ceil() as usize;
    Ok(sorted[lo] * (1.0 - position.fract()) + sorted[hi] * position.fract())
}

/// Median using the same interpolation convention as [`percentile`].
pub fn median(values: &[f64]) -> Result<f64, BenchError> {
    percentile(values, 0.5)
}

/// SplitMix64 generator; wrapping arithmetic and little-endian bytes define the stream.
pub struct SplitMix64(u64);

impl SplitMix64 {
    /// Start a stream at the supplied configuration seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advance using the SplitMix64 increment and two mixing multipliers.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// Generate exactly `size` bytes, restarting the documented stream for each buffer.
pub fn seeded_buffer(seed: u64, size: usize) -> Vec<u8> {
    let mut rng = SplitMix64::new(seed);
    let mut buffer = vec![0; size];
    for chunk in buffer.chunks_mut(8) {
        chunk.copy_from_slice(&rng.next_u64().to_le_bytes()[..chunk.len()]);
    }
    buffer
}

/// Compute a raw 32-byte digest on the calling thread, without parallel hashing.
pub fn hash_bytes(algorithm: &str, bytes: &[u8]) -> Result<[u8; 32], BenchError> {
    match algorithm {
        "sha256" => Ok(Sha256::digest(bytes).into()),
        "blake3" => Ok(*blake3::hash(bytes).as_bytes()),
        _ => Err(BenchError::UnsupportedAlgorithm(algorithm.to_owned())),
    }
}

fn check_vector(algorithm: &'static str, bytes: &[u8], expected: &str) -> Result<(), BenchError> {
    if hex::encode(hash_bytes(algorithm, bytes)?) != expected {
        return Err(BenchError::KnownAnswer(algorithm));
    }
    Ok(())
}

/// Check SHA-256 and BLAKE3 against empty and `abc` known-answer vectors.
pub fn check_known_answers() -> Result<(), BenchError> {
    for (algorithm, bytes, expected) in [
        (
            "sha256",
            &b""[..],
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        ),
        (
            "sha256",
            &b"abc"[..],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            "blake3",
            &b""[..],
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        ),
        (
            "blake3",
            &b"abc"[..],
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
        ),
    ] {
        check_vector(algorithm, bytes, expected)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_computed_statistics() {
        assert_eq!(median(&[9.0, 1.0, 3.0]).unwrap(), 3.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]).unwrap(), 2.5);
        assert_eq!(median(&[7.0]).unwrap(), 7.0);
        assert_eq!(percentile(&[0.0, 10.0, 20.0], 0.05).unwrap(), 1.0);
        assert_eq!(percentile(&[0.0, 10.0, 20.0], 0.95).unwrap(), 19.0);
        assert_eq!(percentile(&[7.0], 0.95).unwrap(), 7.0);
        assert_eq!(percentile(&[2.0, 4.0], 0.0).unwrap(), 2.0);
        assert_eq!(percentile(&[2.0, 4.0], 1.0).unwrap(), 4.0);
    }

    #[test]
    fn invalid_statistics() {
        assert_eq!(median(&[]), Err(BenchError::Empty));
        for p in [-0.1, 1.1, f64::NAN] {
            assert_eq!(percentile(&[1.0], p), Err(BenchError::InvalidStatistic));
        }
        assert_eq!(median(&[f64::INFINITY]), Err(BenchError::InvalidStatistic));
    }

    #[test]
    fn deterministic_exact_buffers() {
        for size in [0, 1, 7, 8, 9, 1024] {
            assert_eq!(seeded_buffer(12, size).len(), size);
            assert_eq!(seeded_buffer(12, size), seeded_buffer(12, size));
        }
        assert_ne!(seeded_buffer(12, 32), seeded_buffer(13, 32));
        assert_eq!(SplitMix64::new(0).next_u64(), 0xe220a8397b1dcdaf);
    }

    #[test]
    fn known_answers_and_wrong_vector() {
        check_known_answers().unwrap();
        for algorithm in ["sha256", "blake3"] {
            assert_eq!(
                check_vector(algorithm, b"abc", &"00".repeat(32)),
                Err(BenchError::KnownAnswer(algorithm))
            );
        }
    }
}
