//! Review 3: the neighbours of the two gates that take the divide inside
//! `exp`. The exhaustive test walks runs of consecutive bit patterns, so each
//! neighbour shares its 16-wide step with a special gate and only takes the
//! divide. Here each one is in a step without any, so it takes the multiply.
#![cfg(target_arch = "aarch64")]

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::Backend;
use platform_api::CpuFeatures;

#[test]
fn neighbours_of_the_divide_gates_are_right_with_the_multiply() {
    let neon = Aarch64::new(CpuFeatures {
        neon: true,
        dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
        fp16: std::arch::is_aarch64_feature_detected!("fp16"),
        ..Default::default()
    });
    let special = [0xC115_B844u32, 0xC12B_E687];
    let up = [1.0f32; 16];
    for s in special {
        for bits in s - 4096..=s + 4096 {
            if special.contains(&bits) {
                continue;
            }
            let mut got = [f32::from_bits(bits); 16];
            let mut want = got;
            neon.silu_mul(&mut got, &up);
            Scalar.silu_mul(&mut want, &up);
            assert_eq!(got[0].to_bits(), want[0].to_bits(), "gate {bits:08x}");
        }
    }
}
