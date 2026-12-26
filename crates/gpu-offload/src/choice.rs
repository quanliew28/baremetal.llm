//! Which side computes a matmul, from measured rates
//! (`docs/phase28/GPU-PERFORMANCE.md`): off unless [`GpuBackend::set_choice`]
//! asks for it. And which side a whole model goes to: [`place`].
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

/// Where a model runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// Split between the CPU and the GPU.
    Split,
    /// On the CPU alone, and why.
    Cpu(&'static str),
}

/// Where a model runs sooner, from its header alone: `main` is the type that
/// most of its weight bytes have, `width` its embedding length. So the GPU need
/// not be started, nor a weight read, for a model it would slow down. The same
/// file always gets the same answer.
pub fn place(main: &str, width: Option<u64>) -> Place {
    // The only type that is split and was measured faster so. `Q3_K` is split
    // too, but as the output head of such a model.
    if main != GgmlType::TQ1_0.name() {
        return Place::Cpu("the GPU is faster for ternary weights only");
    }
    // The smallest matrices of a layer are about `width` squared.
    let width = usize::try_from(width.unwrap_or(0)).unwrap_or(usize::MAX);
    if gpu_wins(GgmlType::TQ1_0, width, width) {
        Place::Split
    } else {
        Place::Cpu("its matrices are too small for the GPU")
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

    #[test]
    fn only_a_large_ternary_model_is_split() {
        assert_eq!(place("TQ1_0", Some(5120)), Place::Split);
        assert_eq!(place("TQ1_0", Some(2048)), Place::Split);
        assert_eq!(place("TQ1_0", Some(u64::MAX)), Place::Split);
        for (main, width) in [
            ("TQ1_0", Some(2047)),
            ("TQ1_0", None),
            ("Q4_0", Some(5120)),
            ("Q8_0", Some(576)),
            ("Q4_K", Some(1024)),
            ("Q3_K", Some(5120)),
            ("F16", Some(5120)),
            ("", Some(5120)),
        ] {
            assert!(
                matches!(place(main, width), Place::Cpu(_)),
                "{main} {width:?}"
            );
        }
    }
}
