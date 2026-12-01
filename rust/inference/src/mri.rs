//! Branch MRI preprocessing matching the Python z,c,y,x cache representation.
use crate::{validate_input, InferenceError};

/// MRI preprocessing contract failures.
#[derive(Debug, thiserror::Error)]
pub enum MriError {
    /// Invalid volume or slab dimensions.
    #[error("require positive Z4HW, H/W multiples of 16 for slabs, k=1/3/5 and valid bounds")]
    Dimensions,
    /// No positive first-sequence connected component.
    #[error("empty MRI brain")]
    EmptyBrain,
    /// Nonfinite intensities or statistics.
    #[error("nonfinite MRI intensities or statistics")]
    NonFinite,
    /// Incorrect array length or overflow.
    #[error(transparent)]
    Shape(#[from] InferenceError),
}

fn validate(volume: &[f32], shape: [usize; 4]) -> Result<(), MriError> {
    validate_input(&shape, volume)?;
    if shape.contains(&0) || shape[1] != 4 {
        return Err(MriError::Dimensions);
    }
    if volume.iter().any(|v| !v.is_finite()) {
        return Err(MriError::NonFinite);
    }
    Ok(())
}

/// Largest six-connected positive first-sequence component, in z,y,x order.
/// Equal sizes choose the first label in x,y,z traversal, matching scipy.ndimage.label
/// on Python's transposed mask and the stable sort in `regions.largest`.
pub fn brain_mask(volume: &[f32], shape: [usize; 4]) -> Result<Vec<bool>, MriError> {
    validate(volume, shape)?;
    let [depth, _, rows, cols] = shape;
    let plane = rows * cols;
    let mut seen = vec![false; depth * plane];
    let mut best = Vec::new();
    for x in 0..cols {
        for y in 0..rows {
            for z in 0..depth {
                let seed = z * plane + y * cols + x;
                if seen[seed] || volume[(z * 4) * plane + y * cols + x] <= 0.0 {
                    continue;
                }
                seen[seed] = true;
                let mut component = vec![seed];
                let mut cursor = 0;
                while cursor < component.len() {
                    let i = component[cursor];
                    cursor += 1;
                    let (iz, iy, ix) = (i / plane, i % plane / cols, i % cols);
                    let neighbors = [
                        (iz > 0).then(|| i - plane),
                        (iz + 1 < depth).then_some(i + plane),
                        (iy > 0).then(|| i - cols),
                        (iy + 1 < rows).then_some(i + cols),
                        (ix > 0).then(|| i - 1),
                        (ix + 1 < cols).then_some(i + 1),
                    ];
                    for n in neighbors.into_iter().flatten() {
                        let nz = n / plane;
                        if !seen[n] && volume[(nz * 4) * plane + n % plane] > 0.0 {
                            seen[n] = true;
                            component.push(n);
                        }
                    }
                }
                if component.len() > best.len() {
                    best = component;
                }
            }
        }
    }
    if best.is_empty() {
        return Err(MriError::EmptyBrain);
    }
    seen.fill(false);
    for i in best {
        seen[i] = true;
    }
    Ok(seen)
}

/// Input-derived per-sequence population statistics and exact z,y,x brain mask.
pub struct Statistics {
    /// Means computed in float64 and rounded once to float32.
    pub mean: [f32; 4],
    /// Population standard deviations, rounded once to float32 (zero stays zero).
    pub std: [f32; 4],
    /// Largest positive first-sequence component.
    pub brain: Vec<bool>,
}

/// Compute two-pass float64 population statistics over brain voxels in z,y,x order.
pub fn normalization_stats(volume: &[f32], shape: [usize; 4]) -> Result<Statistics, MriError> {
    let brain = brain_mask(volume, shape)?;
    let plane = shape[2] * shape[3];
    let count = brain.iter().filter(|v| **v).count() as f64;
    let mut means = [0.0_f64; 4];
    for (i, active) in brain.iter().enumerate() {
        if *active {
            for (c, mean) in means.iter_mut().enumerate() {
                *mean += f64::from(volume[(i / plane * 4 + c) * plane + i % plane]);
            }
        }
    }
    for mean in &mut means {
        *mean /= count;
    }
    let mut variance = [0.0_f64; 4];
    for (i, active) in brain.iter().enumerate() {
        if *active {
            for (c, sum) in variance.iter_mut().enumerate() {
                let delta = f64::from(volume[(i / plane * 4 + c) * plane + i % plane]) - means[c];
                *sum += delta * delta;
            }
        }
    }
    let mean = means.map(|v| v as f32);
    let std = variance.map(|v| (v / count).sqrt() as f32);
    if mean.iter().chain(&std).any(|v| !v.is_finite()) {
        return Err(MriError::NonFinite);
    }
    Ok(Statistics { mean, std, brain })
}

/// Per-channel z-score with float32 subtraction/division; zero outside the brain.
///
/// Parity uses absolute tolerance 1e-6 plus relative tolerance 1e-6: both sides
/// accumulate statistics in float64 then round to float32, but reduction ordering
/// may differ. This permits a few float32 rounding units without concealing mask,
/// orientation or slab-order errors. Zero standard deviation uses a divisor of one.
pub fn normalize(volume: &[f32], shape: [usize; 4]) -> Result<Vec<f32>, MriError> {
    let stats = normalization_stats(volume, shape)?;
    let plane = shape[2] * shape[3];
    let mut out = vec![0.0; volume.len()];
    for (i, value) in out.iter_mut().enumerate() {
        let z = i / (4 * plane);
        let c = i / plane % 4;
        if stats.brain[z * plane + i % plane] {
            let std = if stats.std[c] > 0.0 {
                stats.std[c]
            } else {
                1.0
            };
            *value = (volume[i] - stats.mean[c]) / std;
            if !value.is_finite() {
                return Err(MriError::NonFinite);
            }
        }
    }
    Ok(out)
}

/// Build N,(4*k),H,W slabs with replicated boundaries and slice-major channels.
pub fn slabs(
    volume: &[f32],
    shape: [usize; 4],
    k: usize,
    start: usize,
    count: usize,
) -> Result<Vec<f32>, MriError> {
    validate(volume, shape)?;
    let [depth, _, rows, cols] = shape;
    if !rows.is_multiple_of(16)
        || !cols.is_multiple_of(16)
        || ![1, 3, 5].contains(&k)
        || count == 0
        || start.checked_add(count).is_none_or(|end| end > depth)
    {
        return Err(MriError::Dimensions);
    }
    let slice = 4 * rows * cols;
    let size = count
        .checked_mul(k)
        .and_then(|v| v.checked_mul(slice))
        .ok_or(InferenceError::ShapeOverflow)?;
    let mut out = Vec::with_capacity(size);
    for z in start..start + count {
        for offset in 0..k {
            let index = (z + offset).saturating_sub(k / 2).min(depth - 1);
            out.extend_from_slice(&volume[index * slice..(index + 1) * slice]);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn six_connectivity_and_python_tie_order() {
        let shape = [2, 4, 2, 2];
        let mut volume = vec![0.0; 32];
        // z,y,x=(1,0,0) is first in x,y,z order, but second in z,y,x order.
        volume[16] = 2.0;
        volume[1] = 3.0;
        let mask = brain_mask(&volume, shape).unwrap();
        assert_eq!(mask.iter().filter(|v| **v).count(), 1);
        assert!(mask[4]);
        assert!(!mask[1]);
        let stats = normalization_stats(&volume, shape).unwrap();
        assert_eq!(stats.mean, [2.0, 0.0, 0.0, 0.0]);
        assert_eq!(stats.std, [0.0; 4]);
        assert!(normalize(&volume, shape).unwrap().iter().all(|v| *v == 0.0));
    }

    #[test]
    fn rejects_invalid_inputs_and_slab_bounds() {
        assert!(matches!(
            normalize(&[0.0; 4], [1, 4, 1, 1]),
            Err(MriError::EmptyBrain)
        ));
        assert!(matches!(
            normalize(&[f32::NAN; 4], [1, 4, 1, 1]),
            Err(MriError::NonFinite)
        ));
        assert!(matches!(
            normalize(&[0.0; 3], [1, 3, 1, 1]),
            Err(MriError::Dimensions)
        ));
        assert!(matches!(
            normalize(&[], [0, 4, 1, 1]),
            Err(MriError::Dimensions)
        ));
        assert!(matches!(
            normalize(&[], [1, 4, 1, 1]),
            Err(MriError::Shape(_))
        ));
        assert!(matches!(
            slabs(&[], [usize::MAX, 4, 16, 16], 1, 0, 1),
            Err(MriError::Shape(_))
        ));
        let volume = vec![1.0; 4 * 16 * 16];
        for (k, start, count) in [
            (0, 0, 1),
            (2, 0, 1),
            (1, 0, 0),
            (1, 1, 1),
            (1, usize::MAX, 1),
        ] {
            assert!(matches!(
                slabs(&volume, [1, 4, 16, 16], k, start, count),
                Err(MriError::Dimensions)
            ));
        }
        assert!(matches!(
            slabs(&[1.0; 4], [1, 4, 1, 1], 1, 0, 1),
            Err(MriError::Dimensions)
        ));
    }
}
