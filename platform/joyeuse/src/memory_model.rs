//! Host-only physical memory safety model for `joyeuse`.
//!
//! This module implements a fail-closed, checked-arithmetic model of physical
//! memory regions and reservations. It performs **no** allocation on the device,
//! contains **no** `unsafe` code, and never hardcodes unverified `joyeuse` RAM
//! addresses.
//!
//! ## M3-A security posture
//!
//! - **Neither** [`Provenance::FirmwareLiveFdt`] nor [`Provenance::DeviceObserved`]
//!   authorizes bare-metal allocation on its own. An FDT describes what firmware
//!   declared; a Linux observation describes what Linux reported. Neither proves
//!   exclusive, safe usability for an independent bare-metal payload.
//! - [`AllocatorOwnershipProof`] is a future-facing sealed boundary with **no**
//!   constructor in M3-A. Consequently, [`MemoryMap::check_allocatable`] always
//!   fails closed with [`MemoryError::OwnershipEvidenceUnavailable`] (or
//!   [`MemoryError::OverlapsReservation`] / [`MemoryError::RegionNotFound`] when
//!   those checks fail first).
//! - **Reservation reclaim is intentionally disabled in M3-A.** No generic
//!   observation or provenance can reclaim CMA, firmware, secure-world, DMA,
//!   framebuffer, ramoops, or any other reserved region.

/// Origin of a memory declaration (descriptive only; **not** allocator proof).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    /// Source is unknown or unverified.
    Unknown,
    /// Android userspace stats (e.g. `/proc/meminfo`). Never usable as free RAM.
    AndroidProcMeminfo,
    /// Generic mainline DTS declaration (often placeholder `size = 0`).
    GenericDts,
    /// Live firmware-provided FDT captured for the target unit.
    /// Proves only what firmware described — **not** exclusive allocator safety.
    FirmwareLiveFdt,
    /// Independently observed on the target physical device (e.g. via Linux).
    /// Proves only what was observed — **not** exclusive allocator safety.
    DeviceObserved,
}

/// Future-facing sealed evidence boundary for allocator eligibility.
///
/// M3-A intentionally provides **no** constructor for this type because no
/// bare-metal device memory ownership validator exists yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocatorOwnershipProof {
    _sealed: (),
}

/// Reason a physical address range must be excluded from allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExclusionReason {
    FirmwareReserved,
    SecureWorld,
    Cma,
    DmaCoherent,
    Framebuffer,
    Ramoops,
    BootPayload,
    DeviceMmio,
    Unverified,
}

impl ExclusionReason {
    /// Returns `true` for classes explicitly protected from reclaim.
    /// In M3-A, **all** reservations are non-reclaimable.
    pub const fn is_protected_reservation(self) -> bool {
        matches!(
            self,
            Self::Cma
                | Self::FirmwareReserved
                | Self::SecureWorld
                | Self::DmaCoherent
                | Self::Framebuffer
                | Self::Ramoops
        )
    }
}

/// Errors produced by memory map validation and fail-closed checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryError {
    EmptyRange,
    AddressOverflow,
    DuplicateMemoryRegion,
    OverlappingMemoryRegions,
    DuplicateReservation,
    OverlappingReservations,
    AndroidStatsForbidden,
    RegionNotFound,
    OwnershipEvidenceUnavailable,
    OverlapsReservation,
    CapacityExceeded,
}

/// Half-open physical address range `[base, base + size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysRange {
    base: u64,
    size: u64,
}

impl PhysRange {
    /// Constructs a validated non-empty physical range with checked end math.
    pub const fn new(base: u64, size: u64) -> Result<Self, MemoryError> {
        if size == 0 {
            return Err(MemoryError::EmptyRange);
        }
        if base.checked_add(size).is_none() {
            return Err(MemoryError::AddressOverflow);
        }
        Ok(Self { base, size })
    }

    pub const fn base(&self) -> u64 {
        self.base
    }

    pub const fn size(&self) -> u64 {
        self.size
    }

    /// Exclusive end address, checked against `u64` overflow.
    pub const fn end_exclusive(&self) -> Option<u64> {
        self.base.checked_add(self.size)
    }

    /// Returns `true` if `self` and `other` share at least one byte.
    pub const fn overlaps(&self, other: &Self) -> Result<bool, MemoryError> {
        let Some(end_a) = self.end_exclusive() else {
            return Err(MemoryError::AddressOverflow);
        };
        let Some(end_b) = other.end_exclusive() else {
            return Err(MemoryError::AddressOverflow);
        };
        Ok(self.base < end_b && other.base < end_a)
    }

    /// Returns `true` if `other` is entirely contained within `self`.
    pub const fn contains(&self, other: &Self) -> Result<bool, MemoryError> {
        let Some(end_a) = self.end_exclusive() else {
            return Err(MemoryError::AddressOverflow);
        };
        let Some(end_b) = other.end_exclusive() else {
            return Err(MemoryError::AddressOverflow);
        };
        Ok(other.base >= self.base && end_b <= end_a)
    }
}

/// Physical memory region declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryRegion {
    range: PhysRange,
    provenance: Provenance,
    /// Always `None` in M3-A because no ownership validator exists yet.
    ownership_proof: Option<AllocatorOwnershipProof>,
}

impl MemoryRegion {
    /// Registers a descriptive physical memory region with **no** allocator
    /// ownership proof.
    pub const fn new(range: PhysRange, provenance: Provenance) -> Self {
        Self {
            range,
            provenance,
            ownership_proof: None,
        }
    }

    pub const fn range(&self) -> PhysRange {
        self.range
    }

    pub const fn provenance(&self) -> Provenance {
        self.provenance
    }
}

/// Reserved/excluded physical memory range.
///
/// Reclaim is intentionally **disabled** in M3-A: every registered reservation
/// remains non-allocatable regardless of provenance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservedRegion {
    range: PhysRange,
    reason: ExclusionReason,
    provenance: Provenance,
}

impl ReservedRegion {
    /// Creates a non-reclaimable reservation.
    pub const fn new(range: PhysRange, reason: ExclusionReason, provenance: Provenance) -> Self {
        Self {
            range,
            reason,
            provenance,
        }
    }

    pub const fn range(&self) -> PhysRange {
        self.range
    }

    pub const fn reason(&self) -> ExclusionReason {
        self.reason
    }

    pub const fn provenance(&self) -> Provenance {
        self.provenance
    }
}

/// Fixed-capacity, `no_std`, fail-closed physical memory map model.
#[derive(Clone, Copy, Debug)]
pub struct MemoryMap<const MAX_REGIONS: usize, const MAX_RESERVED: usize> {
    regions: [Option<MemoryRegion>; MAX_REGIONS],
    region_count: usize,
    reserved: [Option<ReservedRegion>; MAX_RESERVED],
    reserved_count: usize,
}

impl<const MAX_REGIONS: usize, const MAX_RESERVED: usize> Default
    for MemoryMap<MAX_REGIONS, MAX_RESERVED>
{
    fn default() -> Self {
        Self::new()
    }
}

impl<const MAX_REGIONS: usize, const MAX_RESERVED: usize> MemoryMap<MAX_REGIONS, MAX_RESERVED> {
    /// Creates an empty memory map.
    pub const fn new() -> Self {
        Self {
            regions: [None; MAX_REGIONS],
            region_count: 0,
            reserved: [None; MAX_RESERVED],
            reserved_count: 0,
        }
    }

    pub const fn region_count(&self) -> usize {
        self.region_count
    }

    pub const fn reserved_count(&self) -> usize {
        self.reserved_count
    }

    /// Registers a descriptive physical memory region after validating checked
    /// bounds and rejecting Android memory stats, duplicates, and overlaps.
    pub fn add_region(&mut self, region: MemoryRegion) -> Result<(), MemoryError> {
        if region.provenance == Provenance::AndroidProcMeminfo {
            return Err(MemoryError::AndroidStatsForbidden);
        }
        // Re-verify invariant even if constructed elsewhere.
        let _ = PhysRange::new(region.range.base(), region.range.size())?;

        if self.region_count >= MAX_REGIONS {
            return Err(MemoryError::CapacityExceeded);
        }
        let mut i = 0;
        while i < self.region_count {
            if let Some(existing) = self.regions[i] {
                if existing.range == region.range {
                    return Err(MemoryError::DuplicateMemoryRegion);
                }
                if existing.range.overlaps(&region.range)? {
                    return Err(MemoryError::OverlappingMemoryRegions);
                }
            }
            i += 1;
        }
        self.regions[self.region_count] = Some(region);
        self.region_count += 1;
        Ok(())
    }

    /// Registers a non-reclaimable reserved region after rejecting duplicates
    /// and overlaps.
    pub fn add_reservation(&mut self, res: ReservedRegion) -> Result<(), MemoryError> {
        let _ = PhysRange::new(res.range.base(), res.range.size())?;
        if self.reserved_count >= MAX_RESERVED {
            return Err(MemoryError::CapacityExceeded);
        }
        let mut i = 0;
        while i < self.reserved_count {
            if let Some(existing) = self.reserved[i] {
                if existing.range == res.range {
                    return Err(MemoryError::DuplicateReservation);
                }
                if existing.range.overlaps(&res.range)? {
                    return Err(MemoryError::OverlappingReservations);
                }
            }
            i += 1;
        }
        self.reserved[self.reserved_count] = Some(res);
        self.reserved_count += 1;
        Ok(())
    }

    /// Fail-closed allocator eligibility check for `candidate`.
    ///
    /// Order of checks:
    /// 1. Validates `candidate` is non-empty and does not overflow `u64`.
    /// 2. Requires `candidate` to be wholly contained inside a single
    ///    registered [`MemoryRegion`].
    /// 3. Rejects if `candidate` overlaps any registered [`ReservedRegion`].
    /// 4. Requires a valid [`AllocatorOwnershipProof`]. Because M3-A provides
    ///    no ownership proof producer, this step always returns
    ///    [`MemoryError::OwnershipEvidenceUnavailable`].
    pub fn check_allocatable(&self, candidate: PhysRange) -> Result<(), MemoryError> {
        let _ = PhysRange::new(candidate.base(), candidate.size())?;

        let mut containing: Option<MemoryRegion> = None;
        let mut i = 0;
        while i < self.region_count {
            if let Some(region) = self.regions[i] {
                if region.range.contains(&candidate)? {
                    containing = Some(region);
                    break;
                }
            }
            i += 1;
        }

        let Some(region) = containing else {
            return Err(MemoryError::RegionNotFound);
        };

        let mut j = 0;
        while j < self.reserved_count {
            if let Some(res) = self.reserved[j] {
                if res.range.overlaps(&candidate)? {
                    return Err(MemoryError::OverlapsReservation);
                }
            }
            j += 1;
        }

        if region.ownership_proof.is_none() {
            return Err(MemoryError::OwnershipEvidenceUnavailable);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type TestMap = MemoryMap<4, 6>;

    #[test]
    fn fdt_and_device_observed_alone_cannot_authorize_allocation() {
        for provenance in [
            Provenance::Unknown,
            Provenance::GenericDts,
            Provenance::FirmwareLiveFdt,
            Provenance::DeviceObserved,
        ] {
            let mut map = TestMap::new();
            let ram = PhysRange::new(0x8000_0000, 0x1000_0000).unwrap();
            map.add_region(MemoryRegion::new(ram, provenance)).unwrap();
            assert_eq!(
                map.check_allocatable(PhysRange::new(0x8100_0000, 0x0010_0000).unwrap()),
                Err(MemoryError::OwnershipEvidenceUnavailable)
            );
        }
    }

    #[test]
    fn protected_reservations_remain_unavailable_regardless_of_provenance() {
        let ram = PhysRange::new(0x8000_0000, 0x1000_0000).unwrap();
        let reasons = [
            ExclusionReason::FirmwareReserved,
            ExclusionReason::SecureWorld,
            ExclusionReason::Cma,
            ExclusionReason::DmaCoherent,
            ExclusionReason::Framebuffer,
            ExclusionReason::Ramoops,
        ];
        let mut map = TestMap::new();
        map.add_region(MemoryRegion::new(ram, Provenance::DeviceObserved))
            .unwrap();

        for (idx, reason) in reasons.iter().enumerate() {
            assert!(reason.is_protected_reservation());
            let base = 0x8000_0000 + (idx as u64) * 0x0010_0000;
            let res_range = PhysRange::new(base, 0x0001_0000).unwrap();
            map.add_reservation(ReservedRegion::new(
                res_range,
                *reason,
                Provenance::DeviceObserved,
            ))
            .unwrap();
            assert_eq!(
                map.check_allocatable(res_range),
                Err(MemoryError::OverlapsReservation)
            );
        }
    }

    #[test]
    fn rejects_empty_and_overflowing_ranges() {
        assert_eq!(PhysRange::new(0x8000_0000, 0), Err(MemoryError::EmptyRange));
        assert_eq!(
            PhysRange::new(u64::MAX - 0x10, 0x20),
            Err(MemoryError::AddressOverflow)
        );
        assert_eq!(
            PhysRange::new(u64::MAX, 1),
            Err(MemoryError::AddressOverflow)
        );
    }

    #[test]
    fn rejects_duplicate_and_overlapping_regions_and_reservations() {
        let mut map = TestMap::new();
        let r1 = PhysRange::new(0x8000_0000, 0x0200_0000).unwrap();
        let r2_overlap = PhysRange::new(0x8100_0000, 0x0200_0000).unwrap();

        map.add_region(MemoryRegion::new(r1, Provenance::DeviceObserved))
            .unwrap();
        assert_eq!(
            map.add_region(MemoryRegion::new(r1, Provenance::DeviceObserved)),
            Err(MemoryError::DuplicateMemoryRegion)
        );
        assert_eq!(
            map.add_region(MemoryRegion::new(r2_overlap, Provenance::DeviceObserved)),
            Err(MemoryError::OverlappingMemoryRegions)
        );

        let res1 = PhysRange::new(0x8000_0000, 0x0020_0000).unwrap();
        let res2_overlap = PhysRange::new(0x8010_0000, 0x0020_0000).unwrap();
        map.add_reservation(ReservedRegion::new(
            res1,
            ExclusionReason::SecureWorld,
            Provenance::FirmwareLiveFdt,
        ))
        .unwrap();
        assert_eq!(
            map.add_reservation(ReservedRegion::new(
                res1,
                ExclusionReason::SecureWorld,
                Provenance::FirmwareLiveFdt,
            )),
            Err(MemoryError::DuplicateReservation)
        );
        assert_eq!(
            map.add_reservation(ReservedRegion::new(
                res2_overlap,
                ExclusionReason::Cma,
                Provenance::FirmwareLiveFdt,
            )),
            Err(MemoryError::OverlappingReservations)
        );
    }

    #[test]
    fn forbids_android_stats_and_out_of_region_candidates() {
        let mut map = TestMap::new();
        let r = PhysRange::new(0x8000_0000, 0x0400_0000).unwrap();
        assert_eq!(
            map.add_region(MemoryRegion::new(r, Provenance::AndroidProcMeminfo)),
            Err(MemoryError::AndroidStatsForbidden)
        );
        map.add_region(MemoryRegion::new(r, Provenance::FirmwareLiveFdt))
            .unwrap();
        assert_eq!(
            map.check_allocatable(PhysRange::new(0x9000_0000, 0x1000).unwrap()),
            Err(MemoryError::RegionNotFound)
        );
    }

    #[test]
    fn candidate_spanning_adjacent_regions_is_rejected() {
        let mut map = TestMap::new();
        let r1 = PhysRange::new(0x8000_0000, 0x1000).unwrap();
        let r2 = PhysRange::new(0x8000_1000, 0x1000).unwrap();
        map.add_region(MemoryRegion::new(r1, Provenance::DeviceObserved))
            .unwrap();
        map.add_region(MemoryRegion::new(r2, Provenance::DeviceObserved))
            .unwrap();

        assert_eq!(
            map.check_allocatable(PhysRange::new(0x8000_0000, 0x2000).unwrap()),
            Err(MemoryError::RegionNotFound)
        );
    }

    #[test]
    fn one_byte_reservation_overlap_is_rejected() {
        let mut map = TestMap::new();
        let ram = PhysRange::new(0x8000_0000, 0x1000).unwrap();
        let candidate = PhysRange::new(0x8000_0100, 0x10).unwrap();
        let reservation = PhysRange::new(0x8000_010f, 1).unwrap();
        map.add_region(MemoryRegion::new(ram, Provenance::DeviceObserved))
            .unwrap();
        map.add_reservation(ReservedRegion::new(
            reservation,
            ExclusionReason::Unverified,
            Provenance::DeviceObserved,
        ))
        .unwrap();

        assert_eq!(
            map.check_allocatable(candidate),
            Err(MemoryError::OverlapsReservation)
        );
    }
}
