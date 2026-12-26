//! Which side computes a matmul, from measured rates
//! (`docs/phase28/GPU-PERFORMANCE.md`). Off unless [`GpuBackend::set_choice`]
//! asks for it.
//!
//! [`GpuBackend::set_choice`]: crate::GpuBackend::set_choice

use compute::GgmlType;

/// Below this many weights in one call of a ternary or `Q3_K` matrix, the
/// GPU's fixed cost per call is more than the CPU needs for the whole call.
/// CALCULATED from the phone's session 14 profile: about 100 us a call (submit,
/// completion, sensors, copies), 27 G weights/s on the CPU, 88 G on the GPU.
pub const MIN_WEIGHTS: usize = 1 << 22;

/// Whether the GPU is expected to finish a `rows` x `cols` matrix sooner than
/// the CPU. It looks at the shape alone, so every caller of a matrix agrees:
/// not at the batch (a matrix this small costs nothing either way), and not at
/// the temperature (on a warm phone the CPU loses more clock than the GPU).
pub fn gpu_wins(ty: GgmlType, rows: usize, cols: usize) -> bool {
    match ty {
        // Measured slower on the GPU at every size (GPU sessions 5 and 13,
        // session 15 part A).
        GgmlType::Q4_0 | GgmlType::Q8_0 => false,
        // No GPU kernel reads it.
        GgmlType::Q4_1 => false,
        _ => rows.saturating_mul(cols) >= MIN_WEIGHTS,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_and_eight_bit_stay_on_the_cpu_and_small_matrices_too() {
        assert!(!gpu_wins(GgmlType::Q4_0, 1 << 20, 1 << 10));
        assert!(!gpu_wins(GgmlType::Q8_0, 1 << 20, 1 << 10));
        assert!(!gpu_wins(GgmlType::Q4_1, 1 << 20, 1 << 10));
        // Nor has it a layout to go to the GPU in, at any setting.
        for ternary in [crate::Ternary::T2, crate::Ternary::Tq1] {
            assert_eq!(
                split_load::layout::choose(GgmlType::Q4_1, 1536, 576, ternary),
                None
            );
        }
        assert!(!gpu_wins(GgmlType::TQ1_0, 64, 1024));
        // Loyal's smallest ternary matrix, and its output head.
        assert!(gpu_wins(GgmlType::TQ1_0, 5120, 5120));
        assert!(gpu_wins(GgmlType::Q3_K, 248_320, 5120));
        assert!(gpu_wins(GgmlType::TQ1_0, usize::MAX, 2));
    }
}
