//! Source-declared logical CPU count for the joyeuse-compatible mainline DTS.
//!
//! The common DTS lists eight PSCI-enabled logical CPU nodes. Its `cpu-map`
//! layout and compatible override do not establish the physical cluster map,
//! affinity IDs observed at payload entry, or a safe SMP bring-up contract.

/// Number of logical CPU nodes declared by the pinned mainline SM7125 DTS.
/// Evidence: `SOURCE-VERIFIED` in `sc7180.dtsi`; not device-tested.
pub const SOURCE_DECLARED_CPU_COUNT: usize = 8;

/// Returns whether a zero-based logical CPU index is in the source-declared
/// range. This is bookkeeping only; it is not an MPIDR-to-core mapping.
pub const fn is_source_declared_cpu_index(index: usize) -> bool {
    index < SOURCE_DECLARED_CPU_COUNT
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_index_range_matches_source_count() {
        assert!(is_source_declared_cpu_index(0));
        assert!(is_source_declared_cpu_index(SOURCE_DECLARED_CPU_COUNT - 1));
        assert!(!is_source_declared_cpu_index(SOURCE_DECLARED_CPU_COUNT));
    }
}
