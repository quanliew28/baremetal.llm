//! Review 2: a backend wrapper must pass the tiling hint on, or a profiled
//! run splits the interleaved prompt matmul differently from a plain run.
#![cfg(target_arch = "aarch64")]

use backend_aarch64::Aarch64;
use compute::timing::TimingBackend;
use compute::{Backend, GgmlType, WeightMatrix};
use platform_api::CpuFeatures;

#[test]
fn timing_backend_passes_on_wants_wide_rows() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let inner = Aarch64::new(CpuFeatures {
        neon: true,
        dotprod: true,
        ..Default::default()
    });
    let data = [0u8; 4 * 18];
    let w = WeightMatrix::new(GgmlType::Q4_0x4, 4, 32, &data).unwrap();
    assert!(inner.wants_wide_rows(&w));
    let clock = || 0;
    let timing = TimingBackend::new(&inner, &clock);
    assert_eq!(timing.wants_wide_rows(&w), inner.wants_wide_rows(&w));
}
