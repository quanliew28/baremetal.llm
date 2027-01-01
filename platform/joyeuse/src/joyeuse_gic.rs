//! Joyeuse-specific GICv3 documented configuration and fail-closed validation.
//!
//! `documented()` is a descriptive snapshot only. It is never a runtime
//! configuration and never establishes hardware access or initialization.

use crate::gicv3::{
    validate_gicv3, validate_gicv3_documented, CpuInterface, CpuInterfaceAccess, Distributor,
    GicV3, InterruptId, InterruptKind, ItsStatus, Knowledge, MaintenancePpi, PpiConversion,
    Provenance, Redistributor, Region, ValidationError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigurationMode {
    Documented,
    RuntimeCandidate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerRegion {
    pub name: ControllerName,
    pub region: Region,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerName {
    PdcAtoll,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoyeuseGic {
    pub mode: ConfigurationMode,
    pub compatible: Knowledge<&'static str>,
    pub gic: GicV3,
    pub pdc: Knowledge<ControllerRegion>,
    pub logical_cpu_count: Knowledge<usize>,
}

impl JoyeuseGic {
    pub const fn documented() -> Self {
        let mut gic = GicV3::architectural();
        gic.distributor = Knowledge::Known {
            value: Distributor {
                region: Region::new(0x17a0_0000, 0x1_0000),
            },
            provenance: Provenance::LiveDtbReportedInM1,
        };
        gic.redistributor = Knowledge::Known {
            value: Redistributor {
                region: Region::new(0x17a6_0000, 0x10_0000),
                stride: 0x2_0000,
            },
            provenance: Provenance::LiveDtbReportedInM1,
        };
        gic.maintenance_ppi = Knowledge::Known {
            value: MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::Unknown,
                conversion: Knowledge::Unknown,
            },
            provenance: Provenance::LiveDtbReportedInM1,
        };
        gic.its = Knowledge::Known {
            value: ItsStatus::CommonDtsDeclared,
            provenance: Provenance::LinuxSourceDts,
        };
        gic.cpu_interface = Knowledge::Known {
            value: CpuInterface {
                system_register_access: Knowledge::Known {
                    value: CpuInterfaceAccess::ArchitecturalSystemRegisterInterface,
                    provenance: Provenance::ArmArchitecture,
                },
            },
            provenance: Provenance::ArmArchitecture,
        };
        Self {
            mode: ConfigurationMode::Documented,
            compatible: Knowledge::Known {
                value: "arm,gic-v3",
                provenance: Provenance::LinuxSourceDts,
            },
            gic,
            pdc: Knowledge::Known {
                value: ControllerRegion {
                    name: ControllerName::PdcAtoll,
                    region: Region::new(0x0b22_0000, 0x400),
                },
                provenance: Provenance::LiveDtbReportedInM1,
            },
            logical_cpu_count: Knowledge::Known {
                value: 8,
                provenance: Provenance::M1Inventory,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JoyeuseValidationError {
    Architecture(ValidationError),
    RequiredPropertyUnknown,
    RequiredPropertyNotImplemented,
    WrongCompatible,
    WrongGicd,
    WrongGicr,
    WrongStride,
    WrongMaintenancePpi,
    WrongCpuInterface,
    WrongPdc,
    WrongLogicalCpuCount,
    DocumentaryDataUsedAsRuntime,
    RuntimeEvidenceUnavailable,
    RuntimeCpuInterfaceAccessUnavailable,
    RuntimePpiConversionUnavailable,
    RuntimePpiConversionMismatch,
    RuntimePpiConversionNotPpi,
    ItsNotVerified,
}

fn documented_gic_validation(config: &JoyeuseGic) -> Result<(), JoyeuseValidationError> {
    if config.mode != ConfigurationMode::Documented {
        return Err(JoyeuseValidationError::DocumentaryDataUsedAsRuntime);
    }
    match config.compatible {
        Knowledge::Known {
            value: "arm,gic-v3",
            ..
        } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongCompatible),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.pdc {
        Knowledge::Known {
            value:
                ControllerRegion {
                    name: ControllerName::PdcAtoll,
                    region:
                        Region {
                            base: 0x0b22_0000,
                            size: 0x400,
                        },
                },
            ..
        } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongPdc),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.logical_cpu_count {
        Knowledge::Known { value: 8, .. } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongLogicalCpuCount),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    validate_gicv3_documented(&config.gic).map_err(JoyeuseValidationError::Architecture)?;

    // Keep generic architectural checks separate from the Joyeuse-specific
    // documented snapshot. Structural validity alone does not make alternate,
    // caller-supplied platform values canonical.
    let canonical = JoyeuseGic::documented();
    if config.gic.distributor.value() != canonical.gic.distributor.value() {
        return Err(JoyeuseValidationError::WrongGicd);
    }

    let documented_redistributor = config.gic.redistributor.value();
    let canonical_redistributor = canonical.gic.redistributor.value();
    if documented_redistributor.map(|r| r.region) != canonical_redistributor.map(|r| r.region) {
        return Err(JoyeuseValidationError::WrongGicr);
    }
    if documented_redistributor.map(|r| r.stride) != canonical_redistributor.map(|r| r.stride) {
        return Err(JoyeuseValidationError::WrongStride);
    }

    if config.gic.maintenance_ppi.value() != canonical.gic.maintenance_ppi.value() {
        return Err(JoyeuseValidationError::WrongMaintenancePpi);
    }

    let documented_cpu_access = config
        .gic
        .cpu_interface
        .value()
        .map(|cpu| cpu.system_register_access.value());
    let canonical_cpu_access = canonical
        .gic
        .cpu_interface
        .value()
        .map(|cpu| cpu.system_register_access.value());
    if documented_cpu_access != canonical_cpu_access {
        return Err(JoyeuseValidationError::WrongCpuInterface);
    }

    if config.gic.its.value() != canonical.gic.its.value() {
        return Err(JoyeuseValidationError::ItsNotVerified);
    }
    Ok(())
}

pub fn validate_documented(
    config: &JoyeuseGic,
) -> Result<ValidatedDocumented, JoyeuseValidationError> {
    documented_gic_validation(config)?;
    match config.gic.its {
        Knowledge::Known {
            value: ItsStatus::CommonDtsDeclared,
            ..
        }
        | Knowledge::Known {
            value: ItsStatus::NotVerified,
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
        | Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
    }
    Ok(ValidatedDocumented { _sealed: () })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedDocumented {
    _sealed: (),
}

pub fn validate_runtime(config: &JoyeuseGic) -> Result<ValidatedRuntime, JoyeuseValidationError> {
    if config.mode != ConfigurationMode::RuntimeCandidate {
        return Err(JoyeuseValidationError::DocumentaryDataUsedAsRuntime);
    }
    let required = [
        config.compatible.provenance(),
        config.gic.distributor.provenance(),
        config.gic.redistributor.provenance(),
        config.gic.maintenance_ppi.provenance(),
        config.gic.its.provenance(),
        config.gic.cpu_interface.provenance(),
        config.pdc.provenance(),
        config.logical_cpu_count.provenance(),
    ];
    if required
        .iter()
        .any(|p| !matches!(p, Some(Provenance::RuntimeObserved)))
    {
        return Err(JoyeuseValidationError::RuntimeEvidenceUnavailable);
    }
    match config.compatible {
        Knowledge::Known {
            value: "arm,gic-v3",
            ..
        } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongCompatible),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.gic.distributor {
        Knowledge::Known {
            value:
                Distributor {
                    region:
                        Region {
                            base: 0x17a0_0000,
                            size: 0x1_0000,
                        },
                },
            ..
        } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongGicd),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.gic.redistributor {
        Knowledge::Known {
            value:
                Redistributor {
                    region:
                        Region {
                            base: 0x17a6_0000,
                            size: 0x10_0000,
                        },
                    stride: 0x2_0000,
                },
            ..
        } => {}
        Knowledge::Known {
            value:
                Redistributor {
                    region:
                        Region {
                            base: 0x17a6_0000,
                            size: 0x10_0000,
                        },
                    stride,
                },
            ..
        } if stride != 0x2_0000 => return Err(JoyeuseValidationError::WrongStride),
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongGicr),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.gic.maintenance_ppi {
        Knowledge::Known {
            value:
                MaintenancePpi {
                    dt_specifier: 9,
                    interrupt_id,
                    conversion,
                },
            ..
        } => {
            match interrupt_id {
                Knowledge::Known {
                    value:
                        InterruptId {
                            kind: InterruptKind::Ppi,
                            id: 25,
                        },
                    ..
                } => {}
                Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongMaintenancePpi),
                Knowledge::Unknown => {
                    return Err(JoyeuseValidationError::RuntimePpiConversionUnavailable)
                }
                Knowledge::NotImplemented => {
                    return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
                }
            }
            if interrupt_id.provenance() != Some(Provenance::RuntimeObserved) {
                return Err(JoyeuseValidationError::RuntimeEvidenceUnavailable);
            }
            match conversion {
                Knowledge::Known {
                    value:
                        PpiConversion::Verified {
                            dt_specifier: 9,
                            interrupt_id:
                                InterruptId {
                                    kind: InterruptKind::Ppi,
                                    id: 25,
                                },
                        },
                    ..
                } => {}
                Knowledge::Known {
                    value:
                        PpiConversion::Verified {
                            interrupt_id:
                                InterruptId {
                                    kind:
                                        InterruptKind::Spi | InterruptKind::Sgi | InterruptKind::Lpi,
                                    ..
                                },
                            ..
                        },
                    ..
                } => return Err(JoyeuseValidationError::RuntimePpiConversionNotPpi),
                Knowledge::Known {
                    value: PpiConversion::Verified { .. },
                    ..
                } => return Err(JoyeuseValidationError::RuntimePpiConversionMismatch),
                Knowledge::Known {
                    value: PpiConversion::Unverified,
                    ..
                } => return Err(JoyeuseValidationError::RuntimePpiConversionUnavailable),
                Knowledge::Known {
                    value: PpiConversion::NotImplemented,
                    ..
                }
                | Knowledge::NotImplemented => {
                    return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
                }
                Knowledge::Unknown => {
                    return Err(JoyeuseValidationError::RuntimePpiConversionUnavailable)
                }
            }
        }
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongMaintenancePpi),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.gic.cpu_interface {
        Knowledge::Known {
            value:
                CpuInterface {
                    system_register_access:
                        Knowledge::Known {
                            value: CpuInterfaceAccess::RuntimeAccessEstablished,
                            ..
                        },
                },
            ..
        } => {}
        Knowledge::Known {
            value:
                CpuInterface {
                    system_register_access:
                        Knowledge::Known {
                            value: CpuInterfaceAccess::RuntimeAccessNotEstablished,
                            ..
                        },
                },
            ..
        } => return Err(JoyeuseValidationError::RuntimeCpuInterfaceAccessUnavailable),
        Knowledge::Known {
            value:
                CpuInterface {
                    system_register_access:
                        Knowledge::Known {
                            value: CpuInterfaceAccess::ArchitecturalSystemRegisterInterface,
                            ..
                        },
                },
            ..
        } => return Err(JoyeuseValidationError::WrongCpuInterface),
        Knowledge::Known {
            value:
                CpuInterface {
                    system_register_access: Knowledge::Unknown,
                },
            ..
        } => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::Known {
            value:
                CpuInterface {
                    system_register_access: Knowledge::NotImplemented,
                },
            ..
        } => return Err(JoyeuseValidationError::RequiredPropertyNotImplemented),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.pdc {
        Knowledge::Known {
            value:
                ControllerRegion {
                    name: ControllerName::PdcAtoll,
                    region:
                        Region {
                            base: 0x0b22_0000,
                            size: 0x400,
                        },
                },
            ..
        } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongPdc),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    match config.logical_cpu_count {
        Knowledge::Known { value: 8, .. } => {}
        Knowledge::Known { .. } => return Err(JoyeuseValidationError::WrongLogicalCpuCount),
        Knowledge::Unknown => return Err(JoyeuseValidationError::RequiredPropertyUnknown),
        Knowledge::NotImplemented => {
            return Err(JoyeuseValidationError::RequiredPropertyNotImplemented)
        }
    }
    if config
        .gic
        .cpu_interface
        .value()
        .and_then(|cpu| cpu.system_register_access.provenance())
        != Some(Provenance::RuntimeObserved)
    {
        return Err(JoyeuseValidationError::RuntimeEvidenceUnavailable);
    }
    if config
        .gic
        .maintenance_ppi
        .value()
        .and_then(|ppi| ppi.conversion.provenance())
        != Some(Provenance::RuntimeObserved)
    {
        return Err(JoyeuseValidationError::RuntimeEvidenceUnavailable);
    }
    validate_gicv3(&config.gic).map_err(JoyeuseValidationError::Architecture)?;
    Ok(ValidatedRuntime { _sealed: () })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedRuntime {
    _sealed: (),
}

pub fn validate_interrupt(
    expected: InterruptKind,
    id: InterruptId,
) -> Result<(), JoyeuseValidationError> {
    crate::gicv3::validate_interrupt_id(expected, id).map_err(JoyeuseValidationError::Architecture)
}

pub fn documented_config() -> JoyeuseGic {
    JoyeuseGic::documented()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joyeuse_documented_configuration_is_descriptive_and_complete() {
        let config = documented_config();
        assert_eq!(config.mode, ConfigurationMode::Documented);
        assert_eq!(
            config.gic.distributor.value().unwrap().region.base,
            0x17a0_0000
        );
        assert_eq!(
            config.gic.redistributor.value().unwrap().region.base,
            0x17a6_0000
        );
        assert_eq!(config.gic.redistributor.value().unwrap().stride, 0x2_0000);
        assert_eq!(config.gic.maintenance_ppi.value().unwrap().dt_specifier, 9);
        assert_eq!(
            validate_documented(&config),
            Ok(ValidatedDocumented { _sealed: () })
        );
    }

    #[test]
    fn gicd_gicr_regions_and_overlap() {
        let mut config = documented_config();
        assert_eq!(
            validate_documented(&config),
            Ok(ValidatedDocumented { _sealed: () })
        );
        config.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a0_0000, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::RegionOverlap
            ))
        );
    }

    #[test]
    fn documented_validation_rejects_noncanonical_joyeuse_gic_values() {
        let canonical = documented_config();
        assert_eq!(
            validate_documented(&canonical),
            Ok(ValidatedDocumented { _sealed: () })
        );

        let mut config = canonical;
        config.gic.distributor = Knowledge::known(
            Distributor {
                region: Region::new(0x17a1_0000, 0x1_0000),
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::WrongGicd)
        );

        config = canonical;
        config.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a7_0000, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::WrongGicr)
        );

        config = canonical;
        config.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0000, 0x10_0000),
                stride: 0x1_0000,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::WrongStride)
        );

        config = canonical;
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 10,
                interrupt_id: Knowledge::Unknown,
                conversion: Knowledge::Unknown,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::WrongMaintenancePpi)
        );

        config = canonical;
        config.gic.cpu_interface = Knowledge::known(
            CpuInterface {
                system_register_access: Knowledge::known(
                    CpuInterfaceAccess::RuntimeAccessEstablished,
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::WrongCpuInterface)
        );

        config = canonical;
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::Inferred,
                ),
                conversion: Knowledge::Unknown,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::WrongMaintenancePpi)
        );

        config = canonical;
        config.gic.its = Knowledge::known(ItsStatus::OperationallyVerified, Provenance::Inferred);
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::ItsNotVerified)
        );
    }

    #[test]
    fn zero_size_and_unaligned_regions_fail() {
        let mut config = documented_config();
        config.gic.distributor = Knowledge::known(
            Distributor {
                region: Region::new(0x17a0_0000, 0),
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::EmptyRegion
            ))
        );
        config = documented_config();
        config.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0001, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::MisalignedRedistributor
            ))
        );
    }

    #[test]
    fn invalid_stride_and_maintenance_ppi_fail() {
        let mut config = documented_config();
        config.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0000, 0x10_0000),
                stride: 0x3_0000,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::InvalidRedistributorStride(0x3_0000)
            ))
        );
        config = documented_config();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 16,
                interrupt_id: Knowledge::Unknown,
                conversion: Knowledge::Unknown,
            },
            Provenance::LiveDtbReportedInM1,
        );
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::InterruptIdOutOfRange {
                    kind: InterruptKind::Ppi,
                    id: 16,
                }
            ))
        );
    }

    #[test]
    fn unknown_and_incomplete_fail_closed() {
        let mut config = documented_config();
        config.gic.distributor = Knowledge::Unknown;
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::RequiredPropertyUnknown
            ))
        );
        config = documented_config();
        config.gic.redistributor = Knowledge::NotImplemented;
        assert_eq!(
            validate_documented(&config),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::RequiredPropertyNotImplemented
            ))
        );
    }

    #[test]
    fn its_not_verified_and_runtime_documentary_rejection() {
        let config = documented_config();
        assert_eq!(
            validate_documented(&config),
            Ok(ValidatedDocumented { _sealed: () })
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::DocumentaryDataUsedAsRuntime)
        );
        let mut runtime = config;
        runtime.mode = ConfigurationMode::RuntimeCandidate;
        assert_eq!(
            validate_runtime(&runtime),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );
    }

    #[test]
    fn interrupt_types_and_maintenance_ppi() {
        assert_eq!(
            validate_interrupt(
                InterruptKind::Sgi,
                InterruptId::new(InterruptKind::Sgi, 15).unwrap()
            ),
            Ok(())
        );
        assert_eq!(
            validate_interrupt(
                InterruptKind::Ppi,
                InterruptId::new(InterruptKind::Ppi, 31).unwrap()
            ),
            Ok(())
        );
        assert_eq!(
            validate_interrupt(
                InterruptKind::Spi,
                InterruptId::new(InterruptKind::Spi, 1019).unwrap()
            ),
            Ok(())
        );
        assert_eq!(
            validate_interrupt(
                InterruptKind::Lpi,
                InterruptId::new(InterruptKind::Lpi, 8192).unwrap()
            ),
            Ok(())
        );
        assert_eq!(
            validate_interrupt(
                InterruptKind::Ppi,
                InterruptId::new(InterruptKind::Spi, 32).unwrap()
            ),
            Err(JoyeuseValidationError::Architecture(
                ValidationError::InterruptKindIncompatible {
                    expected: InterruptKind::Ppi,
                    actual: InterruptKind::Spi,
                }
            ))
        );
    }

    fn runtime_candidate() -> JoyeuseGic {
        let mut config = documented_config();
        config.mode = ConfigurationMode::RuntimeCandidate;
        config.compatible = Knowledge::known("arm,gic-v3", Provenance::RuntimeObserved);
        config.gic.distributor = Knowledge::known(
            Distributor {
                region: Region::new(0x17a0_0000, 0x1_0000),
            },
            Provenance::RuntimeObserved,
        );
        config.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0000, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::RuntimeObserved,
        );
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        config.gic.its = Knowledge::known(
            ItsStatus::OperationallyVerified,
            Provenance::RuntimeObserved,
        );
        config.gic.cpu_interface = Knowledge::known(
            CpuInterface {
                system_register_access: Knowledge::known(
                    CpuInterfaceAccess::RuntimeAccessEstablished,
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        config.pdc = Knowledge::known(
            ControllerRegion {
                name: ControllerName::PdcAtoll,
                region: Region::new(0x0b22_0000, 0x400),
            },
            Provenance::RuntimeObserved,
        );
        config.logical_cpu_count = Knowledge::known(8, Provenance::RuntimeObserved);
        config
    }

    #[test]
    fn runtime_candidate_correct_and_joyeuse_values_exact() {
        let config = runtime_candidate();
        assert_eq!(
            validate_runtime(&config),
            Ok(ValidatedRuntime { _sealed: () })
        );
        let mut wrong = runtime_candidate();
        wrong.compatible = Knowledge::known("arm,gic-v2", Provenance::RuntimeObserved);
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongCompatible)
        );
        wrong = runtime_candidate();
        wrong.gic.distributor = Knowledge::known(
            Distributor {
                region: Region::new(0x17a0_0001, 0x1_0000),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongGicd)
        );
        wrong = runtime_candidate();
        wrong.gic.distributor = Knowledge::known(
            Distributor {
                region: Region::new(0x17a0_0000, 0x2_0000),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongGicd)
        );
        wrong = runtime_candidate();
        wrong.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0001, 0x10_0000),
                stride: 0x2_0000,
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongGicr)
        );
        wrong = runtime_candidate();
        wrong.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0000, 0x20_0000),
                stride: 0x2_0000,
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongGicr)
        );
        wrong = runtime_candidate();
        wrong.gic.redistributor = Knowledge::known(
            Redistributor {
                region: Region::new(0x17a6_0000, 0x10_0000),
                stride: 0x1_0000,
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongStride)
        );
        wrong = runtime_candidate();
        wrong.pdc = Knowledge::known(
            ControllerRegion {
                name: ControllerName::PdcAtoll,
                region: Region::new(0x0b22_0001, 0x400),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongPdc)
        );
        wrong = runtime_candidate();
        wrong.logical_cpu_count = Knowledge::known(7, Provenance::RuntimeObserved);
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongLogicalCpuCount)
        );
        wrong = runtime_candidate();
        wrong.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 26).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongMaintenancePpi)
        );
        wrong = runtime_candidate();
        wrong.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 24).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&wrong),
            Err(JoyeuseValidationError::WrongMaintenancePpi)
        );
    }

    #[test]
    fn runtime_cpu_interface_and_ppi_conversion_fail_closed() {
        let mut config = runtime_candidate();
        config.gic.cpu_interface = Knowledge::known(
            CpuInterface {
                system_register_access: Knowledge::Unknown,
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RequiredPropertyUnknown)
        );
        config = runtime_candidate();
        config.gic.cpu_interface = Knowledge::known(
            CpuInterface {
                system_register_access: Knowledge::known(
                    CpuInterfaceAccess::RuntimeAccessNotEstablished,
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeCpuInterfaceAccessUnavailable)
        );
        config = runtime_candidate();
        config.gic.cpu_interface = Knowledge::known(
            CpuInterface {
                system_register_access: Knowledge::known(
                    CpuInterfaceAccess::RuntimeAccessEstablished,
                    Provenance::LiveDtbReportedInM1,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );
        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::Unknown,
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimePpiConversionUnavailable)
        );
        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Unverified,
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimePpiConversionUnavailable)
        );
        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Spi, 32).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimePpiConversionNotPpi)
        );
        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 8,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimePpiConversionMismatch)
        );
        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::LiveDtbReportedInM1,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );
    }

    #[test]
    fn maintenance_ppi_interrupt_id_provenance_runtime_validation() {
        let mut config = runtime_candidate();
        assert_eq!(
            validate_runtime(&config),
            Ok(ValidatedRuntime { _sealed: () })
        );

        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::LiveDtbReportedInM1,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );

        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::SourceDocumented,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );

        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::Inferred,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );

        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    Provenance::Unknown,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::RuntimeEvidenceUnavailable)
        );

        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 26).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::WrongMaintenancePpi)
        );

        config = runtime_candidate();
        config.gic.maintenance_ppi = Knowledge::known(
            MaintenancePpi {
                dt_specifier: 9,
                interrupt_id: Knowledge::known(
                    InterruptId::new(InterruptKind::Ppi, 24).unwrap(),
                    Provenance::RuntimeObserved,
                ),
                conversion: Knowledge::known(
                    PpiConversion::Verified {
                        dt_specifier: 9,
                        interrupt_id: InterruptId::new(InterruptKind::Ppi, 25).unwrap(),
                    },
                    Provenance::RuntimeObserved,
                ),
            },
            Provenance::RuntimeObserved,
        );
        assert_eq!(
            validate_runtime(&config),
            Err(JoyeuseValidationError::WrongMaintenancePpi)
        );
    }
}
