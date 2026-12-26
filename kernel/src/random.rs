//! Random bytes for keys and for TLS. There is one source, the phone's
//! hardware generator, and no substitute: without it nothing gets a key.

/// Fills `out`, or leaves zeros and says why not.
pub fn fill(out: &mut [u8]) -> Result<(), &'static str> {
    platform_alioth::random::fill(out).map_err(|e| e.name())
}

/// `bmllm.rng=check`: what the generator is like, without showing its bytes.
/// Counts over 256 KiB: bits that are one, and how often the most and the least
/// frequent byte value came (1,024 is the mean; a good source stays within
/// about 150 of it).
pub fn check(bootargs: Option<&str>) {
    let asked = bootargs.is_some_and(|b| b.split_whitespace().any(|t| t == "bmllm.rng=check"));
    if !asked {
        return;
    }
    println!("BMLLM: RNG check starts");
    let mut counts = [0u32; 256];
    let (mut ones, mut block) = (0u32, [0u8; 1024]);
    let start = crate::board::timer::now_ns();
    for at in 0..256 {
        if let Err(why) = fill(&mut block) {
            return println!("BMLLM: RNG FAIL {} at_kib={}", why, at);
        }
        for &b in &block {
            counts[usize::from(b)] += 1;
            ones += b.count_ones();
        }
    }
    let us = (crate::board::timer::now_ns() - start) / 1000;
    println!(
        "BMLLM: RNG ok kib=256 us={} ones={} of 2097152 least={} most={}",
        us,
        ones,
        counts.iter().min().unwrap_or(&0),
        counts.iter().max().unwrap_or(&0)
    );
}
