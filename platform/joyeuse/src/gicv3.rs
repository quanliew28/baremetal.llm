//! Pure descriptive GICv3 architecture model.
//!
//! This module contains no MMIO, system-register access, allocation, or
//! hardware initialization. It describes architectural properties and
//! caller-supplied evidence states only.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GicVersion {
    V3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provenance {
    Unknown,
    SourceDocumented,
    Inferred,
    ArmArchitecture,
    LinuxSourceDts,
    LiveDtbReportedInM1,
    M1Inventory,
    RuntimeObserved,
    NotApplicable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Knowledge<T> {
    Unknown,
    Known { value: T, provenance: Provenance },
    NotImplemented,
}

impl<T> Knowledge<T> {
    pub const fn known(value: T, provenance: Provenance) -> Self {
        Self::Known { value, provenance }
    }

    pub const fn value(&self) -> Option<&T> {
        match self {
            Self::Known { value, .. } => Some(value),
            Self::Unknown | Self::NotImplemented => None,
        }
    }

    pub const fn provenance(&self) -> Option<Provenance> {
        match self {
            Self::Known { provenance, .. } => Some(*provenance),
            Self::Unknown | Self::NotImplemented => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    pub base: u64,
    pub size: u64,
}

impl Region {
    pub const fn new(base: u64, size: u64) -> Self {
        Self { base, size }
    }

    pub const fn end_exclusive(&self) -> Option<u64> {
        self.base.checked_add(self.size)
    }

    pub const fn overlaps(&self, other: &Self) -> bool {
        match (self.end_exclusive(), other.end_exclusive()) {
            (Some(a), Some(b)) => self.base < b && other.base < a,
            _ => true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Distributor {
    pub region: Region,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Redistributor {
    pub region: Region,
    pub stride: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuInterfaceAccess {
    ArchitecturalSystemRegisterInterface,
    /// Caller-supplied declaration that runtime system-register access was
    /// established. This does not prove hardware access, actual register
    /// reads/writes, EL/security state, permissions, or independent runtime
    /// verification.
    RuntimeAccessEstablished,
    RuntimeAccessNotEstablished,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuInterface {
    pub system_register_access: Knowledge<CpuInterfaceAccess>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterruptKind {
    Sgi,
    Ppi,
    Spi,
    Lpi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterruptId {
    pub kind: InterruptKind,
    pub id: u32,
}

impl InterruptId {
    pub const fn new(kind: InterruptKind, id: u32) -> Result<Self, ValidationError> {
        let valid = match kind {
            InterruptKind::Sgi => id <= 15,
            InterruptKind::Ppi => id >= 16 && id <= 31,
            InterruptKind::Spi => id >= 32 && id <= 1019,
            InterruptKind::Lpi => id >= 8192 && id <= 0xffff_fffe,
        };
        if valid {
            Ok(Self { kind, id })
        } else {
            Err(ValidationError::InterruptIdOutOfRange { kind, id })
        }
    }

    pub const fn classify(id: u32) -> Result<Self, ValidationError> {
        let kind = if id <= 15 {
            InterruptKind::Sgi
        } else if id <= 31 {
            InterruptKind::Ppi
        } else if id <= 1019 {
            InterruptKind::Spi
        } else if id >= 8192 && id <= 0xffff_fffe {
            InterruptKind::Lpi
        } else {
            return Err(ValidationError::InterruptIdReserved(id));
        };
        Ok(Self { kind, id })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InterruptModel {
    pub sgi: Knowledge<InterruptKind>,
    pub ppi: Knowledge<InterruptKind>,
    pub spi: Knowledge<InterruptKind>,
    pub lpi: Knowledge<InterruptKind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaintenancePpi {
    /// Linux DT `GIC_PPI` specifier value. For example, 9 maps to
    /// architectural INTID 25 when the DT conversion is applied.
    pub dt_specifier: u32,
    pub interrupt_id: Knowledge<InterruptId>,
    pub conversion: Knowledge<PpiConversion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpiConversion {
    Unverified,
    /// Caller-supplied declaration that the DT-specifier to architectural
    /// INTID conversion was verified. This does not prove that the conversion
    /// was executed on the device, that hardware/register access occurred, or
    /// that EL, security state, permissions, or independent runtime
    /// verification were established.
    Verified {
        dt_specifier: u32,
        interrupt_id: InterruptId,
    },
    NotImplemented,
}

impl InterruptModel {
    pub const fn architectural() -> Self {
        Self {
            sgi: Knowledge::Known {
                value: InterruptKind::Sgi,
                provenance: Provenance::ArmArchitecture,
            },
            ppi: Knowledge::Known {
                value: InterruptKind::Ppi,
                provenance: Provenance::ArmArchitecture,
            },
            spi: Knowledge::Known {
                value: InterruptKind::Spi,
                provenance: Provenance::ArmArchitecture,
            },
            lpi: Knowledge::Known {
                value: InterruptKind::Lpi,
                provenance: Provenance::ArmArchitecture,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItsStatus {
    CommonDtsDeclared,
    OperationallyVerified,
    NotVerified,
    NotImplemented,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GicV3 {
    pub version: Knowledge<GicVersion>,
    pub distributor: Knowledge<Distributor>,
    pub redistributor: Knowledge<Redistributor>,
    pub cpu_interface: Knowledge<CpuInterface>,
    pub interrupts: InterruptModel,
    pub maintenance_ppi: Knowledge<MaintenancePpi>,
    pub its: Knowledge<ItsStatus>,
}

impl GicV3 {
    pub const fn architectural() -> Self {
        Self {
            version: Knowledge::Known {
                value: GicVersion::V3,
                provenance: Provenance::ArmArchitecture,
            },
            distributor: Knowledge::Unknown,
            redistributor: Knowledge::Unknown,
            cpu_interface: Knowledge::Known {
                value: CpuInterface {
                    system_register_access: Knowledge::Known {
                        value: CpuInterfaceAccess::ArchitecturalSystemRegisterInterface,
                        provenance: Provenance::ArmArchitecture,
                    },
                },
                provenance: Provenance::ArmArchitecture,
            },
            interrupts: InterruptModel::architectural(),
            maintenance_ppi: Knowledge::Unknown,
            its: Knowledge::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValidationError {
    RequiredPropertyUnknown,
    RequiredPropertyNotImplemented,
    InvalidGicVersion,
    EmptyRegion,
    AddressOverflow,
    MisalignedDistributor,
    MisalignedRedistributor,
    RegionOverlap,
    InvalidRedistributorStride(u64),
    InvalidAlignment(u64),
    InterruptIdOutOfRange {
        kind: InterruptKind,
        id: u32,
    },
    InterruptIdReserved(u32),
    InterruptKindIncompatible {
        expected: InterruptKind,
        actual: InterruptKind,
    },
    MaintenancePpiNotPpi,
    ItsNotVerified,
    DocumentaryDataUsedAsRuntime,
}

const fn validate_region_with_error(
    region: Region,
    alignment: u64,
    misalignment: ValidationError,
) -> Result<(), ValidationError> {
    if region.size == 0 {
        return Err(ValidationError::EmptyRegion);
    }
    if region.base.checked_add(region.size).is_none() {
        return Err(ValidationError::AddressOverflow);
    }
    if alignment != 0 && region.base & (alignment - 1) != 0 {
        return Err(misalignment);
    }

    Ok(())
}

pub const fn validate_region(region: Region, alignment: u64) -> Result<(), ValidationError> {
    if alignment == 0 || alignment & (alignment - 1) != 0 {
        return Err(ValidationError::InvalidAlignment(alignment));
    }
    validate_region_with_error(region, alignment, ValidationError::MisalignedDistributor)
}

pub const fn validate_redistributor_stride(stride: u64) -> Result<(), ValidationError> {
    if stride == 0x1_0000 || stride == 0x2_0000 {
        Ok(())
    } else {
        Err(ValidationError::InvalidRedistributorStride(stride))
    }
}

pub fn validate_interrupt_id(
    expected: InterruptKind,
    id: InterruptId,
) -> Result<(), ValidationError> {
    if expected != id.kind {
        return Err(ValidationError::InterruptKindIncompatible {
            expected,
            actual: id.kind,
        });
    }
    match InterruptId::new(id.kind, id.id) {
        Ok(_) => Ok(()),
        Err(error) => Err(error),
    }
}

fn validate_gicv3_with_its(gic: &GicV3, require_its_verified: bool) -> Result<(), ValidationError> {
    match gic.version {
        Knowledge::Known {
            value: GicVersion::V3,
            ..
        } => {}
        Knowledge::Unknown => return Err(ValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => return Err(ValidationError::RequiredPropertyNotImplemented),
    }
    let distributor = match gic.distributor {
        Knowledge::Known { value, .. } => value,
        Knowledge::Unknown => return Err(ValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => return Err(ValidationError::RequiredPropertyNotImplemented),
    };
    let redistributor = match gic.redistributor {
        Knowledge::Known { value, .. } => value,
        Knowledge::Unknown => return Err(ValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => return Err(ValidationError::RequiredPropertyNotImplemented),
    };
    match gic.cpu_interface {
        Knowledge::Known { .. } => {}
        Knowledge::Unknown => return Err(ValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => return Err(ValidationError::RequiredPropertyNotImplemented),
    }
    validate_region_with_error(
        distributor.region,
        0x1_0000,
        ValidationError::MisalignedDistributor,
    )?;
    validate_region_with_error(
        redistributor.region,
        0x1_0000,
        ValidationError::MisalignedRedistributor,
    )?;
    if distributor.region.overlaps(&redistributor.region) {
        return Err(ValidationError::RegionOverlap);
    }
    validate_redistributor_stride(redistributor.stride)?;
    match gic.maintenance_ppi {
        Knowledge::Known { value, .. } => {
            if value.dt_specifier > 15 {
                return Err(ValidationError::InterruptIdOutOfRange {
                    kind: InterruptKind::Ppi,
                    id: value.dt_specifier,
                });
            }
            if let Knowledge::Known { value: id, .. } = value.interrupt_id {
                validate_interrupt_id(InterruptKind::Ppi, id)?;
            }
        }
        Knowledge::Unknown => return Err(ValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => return Err(ValidationError::RequiredPropertyNotImplemented),
    }
    match gic.its {
        Knowledge::Known {
            value: ItsStatus::NotVerified,
            ..
        }
        | Knowledge::Known {
            value: ItsStatus::CommonDtsDeclared,
            ..
        } if require_its_verified => return Err(ValidationError::ItsNotVerified),
        Knowledge::Known {
            value: ItsStatus::NotVerified,
            ..
        }
        | Knowledge::Known {
            value: ItsStatus::CommonDtsDeclared,
            ..
        } => {}
        Knowledge::Known {
            value: ItsStatus::OperationallyVerified,
            ..
        } => {}
        Knowledge::Known {
            value: ItsStatus::NotImplemented,
            ..
        }
        | Knowledge::NotImplemented => return Err(ValidationError::RequiredPropertyNotImplemented),
        Knowledge::Unknown => return Err(ValidationError::RequiredPropertyUnknown),
    }
    Ok(())
}

pub fn validate_gicv3(gic: &GicV3) -> Result<(), ValidationError> {
    validate_gicv3_with_its(gic, true)
}

pub fn validate_gicv3_documented(gic: &GicV3) -> Result<(), ValidationError> {
    validate_gicv3_with_its(gic, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> GicV3 {
        let mut gic = GicV3::architectural();
        gic.distributor = Knowledge::known(
            Distributor {
                region: Region::new(0x17a0_0000, 0x1_0000),
            },
            Provenance::LiveDtbReportedInM1,
        );
        gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0000, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::LiveDtbReportedInM1,
        );
        gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::Unknown,
                conversion: Knowledge::Unknown,
            },
            Provenance::LiveDtbReportedInM1,
        );
        gic.its = Knowledge::known(
            ItsStatus::OperationallyVerified,
            Provenance::RuntimeObserved,
        );
        gic
    }

    #[test]
    fn sgippi_spilpi_and_reserved_ids() {
        assert_eq!(InterruptId::classify(0).unwrap().kind, InterruptKind::Sgi);
        assert_eq!(InterruptId::classify(31).unwrap().kind, InterruptKind::Ppi);
        assert_eq!(InterruptId::classify(32).unwrap().kind, InterruptKind::Spi);
        assert_eq!(
            InterruptId::classify(1019).unwrap().kind,
            InterruptKind::Spi
        );
        assert_eq!(
            InterruptId::classify(8192).unwrap().kind,
            InterruptKind::Lpi
        );
        assert_eq!(
            InterruptId::classify(0xffff_fffe).unwrap().kind,
            InterruptKind::Lpi
        );
        assert_eq!(
            InterruptId::classify(1020),
            Err(ValidationError::InterruptIdReserved(1020))
        );
        assert_eq!(
            InterruptId::classify(0xffff_ffff),
            Err(ValidationError::InterruptIdReserved(0xffff_ffff))
        );
        assert_eq!(InterruptId::classify(15).unwrap().kind, InterruptKind::Sgi);
        assert_eq!(InterruptId::classify(16).unwrap().kind, InterruptKind::Ppi);
        assert_eq!(InterruptId::classify(31).unwrap().kind, InterruptKind::Ppi);
        assert_eq!(InterruptId::classify(32).unwrap().kind, InterruptKind::Spi);
        assert_eq!(
            InterruptId::classify(1019).unwrap().kind,
            InterruptKind::Spi
        );
        assert_eq!(
            InterruptId::classify(1020),
            Err(ValidationError::InterruptIdReserved(1020))
        );
        assert_eq!(
            InterruptId::classify(8191),
            Err(ValidationError::InterruptIdReserved(8191))
        );
        assert_eq!(
            InterruptId::classify(8192).unwrap().kind,
            InterruptKind::Lpi
        );
        assert_eq!(
            InterruptId::classify(0xffff_fffe).unwrap().kind,
            InterruptKind::Lpi
        );
        assert_eq!(
            InterruptId::classify(0xffff_ffff),
            Err(ValidationError::InterruptIdReserved(0xffff_ffff))
        );
    }

    #[test]
    fn incompatible_interrupt_kind_fails() {
        assert_eq!(
            validate_interrupt_id(
                InterruptKind::Ppi,
                InterruptId::new(InterruptKind::Spi, 32).unwrap()
            ),
            Err(ValidationError::InterruptKindIncompatible {
                expected: InterruptKind::Ppi,
                actual: InterruptKind::Spi,
            })
        );
    }

    #[test]
    fn invalid_stride_and_region_fail() {
        assert_eq!(
            validate_redistributor_stride(0x3_0000),
            Err(ValidationError::InvalidRedistributorStride(0x3_0000))
        );
        assert_eq!(
            validate_region(Region::new(0x17a0_0000, 0), 0x1_0000),
            Err(ValidationError::EmptyRegion)
        );
        assert_eq!(
            validate_region(Region::new(0x17a0_0000, 0x1_0000), 0),
            Err(ValidationError::InvalidAlignment(0))
        );
        assert_eq!(
            validate_region(Region::new(0x17a0_0000, 0x1_0000), 3),
            Err(ValidationError::InvalidAlignment(3))
        );
    }

    #[test]
    fn overlap_and_unknown_fail_closed() {
        let mut gic = valid();
        gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a0_0000, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(validate_gicv3(&gic), Err(ValidationError::RegionOverlap));
        gic = valid();
        gic.distributor = Knowledge::Unknown;
        assert_eq!(
            validate_gicv3(&gic),
            Err(ValidationError::RequiredPropertyUnknown)
        );
    }

    #[test]
    fn its_not_verified_fails() {
        let mut gic = valid();
        gic.its = Knowledge::known(ItsStatus::NotVerified, Provenance::M1Inventory);
        assert_eq!(validate_gicv3(&gic), Err(ValidationError::ItsNotVerified));
    }
}
