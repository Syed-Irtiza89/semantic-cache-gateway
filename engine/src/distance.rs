//! SIMD distance kernels for HNSW hot path.
//!
//! On x86_64 with AVX2+FMA we process **8 f32 lanes per instruction** (256-bit),
//! matching the classic C++ intrinsic loop:
//!   load → sub → fmadd(diff, diff, sum) → horizontal reduce.
//!
//! For L2-normalized embeddings, ranking by L2² is identical to ranking by
//! cosine distance because ‖q−p‖² = 2(1 − q·p). We omit sqrt.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Squared Euclidean distance ∑(qᵢ − pᵢ)². No sqrt (relative order only).
#[inline]
pub fn l2_sq_distance(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let dim = a.len().min(b.len());
    if dim == 0 {
        return 0.0;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: slices are readable for `dim` floats; AVX2/FMA checked above.
            return unsafe { l2_sq_distance_avx2(a.as_ptr(), b.as_ptr(), dim) };
        }
    }

    l2_sq_distance_scalar(a, b)
}

/// Direct port of the AVX2 C++ kernel (8-wide fmadd of squared diffs).
///
/// # Safety
/// `p_vect1` / `p_vect2` must be valid for `dim` floats. Caller must ensure AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn l2_sq_distance_avx2(p_vect1: *const f32, p_vect2: *const f32, dim: usize) -> f32 {
    let mut sum = _mm256_setzero_ps();
    let mut i = 0usize;

    // Process 8 floats at a time (256-bit / 32-bit).
    while i + 8 <= dim {
        let v1 = _mm256_loadu_ps(p_vect1.add(i));
        let v2 = _mm256_loadu_ps(p_vect2.add(i));
        let diff = _mm256_sub_ps(v1, v2);
        // sum += diff * diff
        sum = _mm256_fmadd_ps(diff, diff, sum);
        i += 8;
    }

    // Horizontal reduce 8 lanes → scalar (store + sum; portable and clear).
    let mut buffer = [0.0f32; 8];
    _mm256_storeu_ps(buffer.as_mut_ptr(), sum);
    let mut final_dist = 0.0f32;
    for lane in buffer {
        final_dist += lane;
    }

    // Tail (dims not multiple of 8 — MiniLM 384 is exact, but keep general).
    while i < dim {
        let d = *p_vect1.add(i) - *p_vect2.add(i);
        final_dist += d * d;
        i += 1;
    }
    final_dist
}

#[inline]
pub fn l2_sq_distance_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            let d = a[i + k] - b[i + k];
            sum += d * d;
        }
        i += 8;
    }
    while i < n {
        let d = a[i] - b[i];
        sum += d * d;
        i += 1;
    }
    sum
}

/// Cosine for L2-normalized vectors (= unit-dot). Uses AVX2 FMA when available.
#[inline]
pub fn cosine_unit(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_avx2(a.as_ptr(), b.as_ptr(), a.len().min(b.len())) }
                .clamp(-1.0, 1.0);
        }
    }
    scalar_dot(a, b).clamp(-1.0, 1.0)
}

/// Prefer SIMD path; alias kept for callers/benches.
#[inline]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    cosine_unit(a, b)
}

/// Convert L2² between unit vectors to cosine similarity: cos = 1 − ‖q−p‖² / 2.
#[inline]
pub fn cosine_from_l2_sq_unit(l2_sq: f32) -> f32 {
    (1.0 - 0.5 * l2_sq).clamp(-1.0, 1.0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_avx2(a: *const f32, b: *const f32, dim: usize) -> f32 {
    let mut sum = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= dim {
        let v1 = _mm256_loadu_ps(a.add(i));
        let v2 = _mm256_loadu_ps(b.add(i));
        sum = _mm256_fmadd_ps(v1, v2, sum);
        i += 8;
    }
    let mut buffer = [0.0f32; 8];
    _mm256_storeu_ps(buffer.as_mut_ptr(), sum);
    let mut acc = 0.0f32;
    for lane in buffer {
        acc += lane;
    }
    while i < dim {
        acc += *a.add(i) * *b.add(i);
        i += 1;
    }
    acc
}

#[inline]
pub fn scalar_dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    let mut i = 0;
    while i + 8 <= n {
        sum += a[i] * b[i]
            + a[i + 1] * b[i + 1]
            + a[i + 2] * b[i + 2]
            + a[i + 3] * b[i + 3]
            + a[i + 4] * b[i + 4]
            + a[i + 5] * b[i + 5]
            + a[i + 6] * b[i + 6]
            + a[i + 7] * b[i + 7];
        i += 8;
    }
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// L2-normalize in place. Zero vectors become a unit-x basis vector.
pub fn l2_normalize(v: &mut [f32]) {
    let mut norm_sq = 0.0f32;
    for x in v.iter() {
        norm_sq += x * x;
    }
    if norm_sq <= f32::EPSILON {
        if let Some(first) = v.first_mut() {
            *first = 1.0;
        }
        return;
    }
    let inv = 1.0 / norm_sq.sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// Which SIMD path the process selected at runtime.
pub fn simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return "avx2+fma";
        }
    }
    "scalar"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_unit_vectors_are_one() {
        let mut a = vec![1.0, 2.0, 3.0, 4.0];
        l2_normalize(&mut a);
        let b = a.clone();
        let sim = cosine_unit(&a, &b);
        assert!((sim - 1.0).abs() < 1e-5);
        assert!(l2_sq_distance(&a, &b) < 1e-10);
    }

    #[test]
    fn orthogonal_approx_zero() {
        let a = [1.0, 0.0, 0.0, 0.0];
        let b = [0.0, 1.0, 0.0, 0.0];
        assert!(cosine_unit(&a, &b).abs() < 1e-6);
        assert!((l2_sq_distance(&a, &b) - 2.0).abs() < 1e-5);
    }

    #[test]
    fn avx2_matches_scalar_on_384() {
        let mut a = vec![0.0f32; 384];
        let mut b = vec![0.0f32; 384];
        for i in 0..384 {
            a[i] = (i as f32 * 0.017).sin();
            b[i] = (i as f32 * 0.023).cos();
        }
        l2_normalize(&mut a);
        l2_normalize(&mut b);
        let simd = l2_sq_distance(&a, &b);
        let scalar = l2_sq_distance_scalar(&a, &b);
        assert!(
            (simd - scalar).abs() < 1e-4,
            "simd={simd} scalar={scalar} backend={}",
            simd_backend()
        );
        let cos_l2 = cosine_from_l2_sq_unit(simd);
        let cos_dot = cosine_unit(&a, &b);
        assert!((cos_l2 - cos_dot).abs() < 1e-4);
    }
}
