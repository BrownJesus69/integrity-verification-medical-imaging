//! Pure lossless CT rescaling, normalization and slab construction.
use crate::{validate_input, InferenceError};
/// CT input contract violations.
#[derive(Debug, thiserror::Error)]
pub enum CtError {
    /// Invalid or missing lossless rescale transform.
    #[error("require slope 1 and a finite integer intercept on every CT slice")]
    Rescale,
    /// Invalid dimensions or slab bounds.
    #[error("require nonempty ZHW, H/W multiples of 16, slab 1/3/5 and valid batch bounds")]
    Dimensions,
    /// Array shape error.
    #[error(transparent)]
    Shape(#[from] InferenceError),
    /// Overflow in rescaled HU.
    #[error("nonfinite rescaled CT value")]
    NonFinite,
}
/// Convert stored values to float32 clipped HU / 1000.
pub fn normalize(
    stored: &[i32],
    slope: Option<f64>,
    intercept: Option<f64>,
) -> Result<Vec<f32>, CtError> {
    let (Some(1.0), Some(intercept)) = (slope, intercept) else {
        return Err(CtError::Rescale);
    };
    if !intercept.is_finite() || intercept.fract() != 0.0 {
        return Err(CtError::Rescale);
    }
    stored
        .iter()
        .map(|v| {
            let hu = (f64::from(*v) + intercept) as f32;
            if !hu.is_finite() {
                return Err(CtError::NonFinite);
            }
            Ok(hu.clamp(-1024.0, 3071.0) / 1000.0_f32)
        })
        .collect()
}
/// Build contiguous NCHW slabs with replicated edge slices.
pub fn slabs(
    volume: &[f32],
    shape: [usize; 3],
    k: usize,
    start: usize,
    count: usize,
) -> Result<Vec<f32>, CtError> {
    validate_input(&shape, volume)?;
    let [depth, rows, cols] = shape;
    if shape.contains(&0)
        || !rows.is_multiple_of(16)
        || !cols.is_multiple_of(16)
        || ![1, 3, 5].contains(&k)
        || count == 0
        || start.checked_add(count).is_none_or(|end| end > depth)
    {
        return Err(CtError::Dimensions);
    }
    let plane = rows * cols;
    let size = count
        .checked_mul(k)
        .and_then(|v| v.checked_mul(plane))
        .ok_or(InferenceError::ShapeOverflow)?;
    let mut out = Vec::with_capacity(size);
    for z in start..start + count {
        for channel in 0..k {
            let index = (z + channel).saturating_sub(k / 2).min(depth - 1);
            out.extend_from_slice(&volume[index * plane..(index + 1) * plane]);
        }
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lossless_and_edges() {
        assert_eq!(
            normalize(&[-2000, -1024, 0, 3071, 5000], Some(1.0), Some(0.0)).unwrap(),
            [-1.024, -1.024, 0.0, 3.071, 3.071]
        );
        for (s, i) in [
            (None, Some(0.0)),
            (Some(1.0), None),
            (Some(2.0), Some(0.0)),
            (Some(1.0), Some(0.5)),
        ] {
            assert!(normalize(&[0], s, i).is_err());
        }
        let volume: Vec<f32> = [1.0, 2.0].into_iter().flat_map(|v| vec![v; 256]).collect();
        for (z, want) in [(0, [1.0, 1.0, 2.0]), (1, [1.0, 2.0, 2.0])] {
            let out = slabs(&volume, [2, 16, 16], 3, z, 1).unwrap();
            assert_eq!([out[0], out[256], out[512]], want);
        }
        for k in [1, 5] {
            let out = slabs(&volume, [2, 16, 16], k, 0, 2).unwrap();
            for z in 0..2 {
                for channel in 0..k {
                    let expected = if (z + channel).saturating_sub(k / 2) == 0 {
                        1.0
                    } else {
                        2.0
                    };
                    assert!(out[(z * k + channel) * 256..(z * k + channel + 1) * 256]
                        .iter()
                        .all(|v| *v == expected));
                }
            }
        }
        assert!(slabs(&vec![0.0; 15 * 16], [1, 15, 16], 1, 0, 1).is_err());
    }
}
