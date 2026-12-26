//! Host-only, fail-closed validation of a future Joyeuse payload contract.
//!
//! The profiles below are validator policy definitions, not claims that a
//! Joyeuse firmware path supplies those states. This crate has no production
//! snapshot/evidence producer. M3-A's allocator gate is used directly and
//! currently denies ownership because M3-A has no proof producer.

use crate::contract_memory::{validate_stack_geometry, StackError, StackLayout, ValidatedStack};
use crate::dtb::{validate_dtb, DtbError, DtbProof};
use crate::memory_model::{MemoryError, MemoryMap, PhysRange};

pub const CONTRACT_MAGIC: u32 = 0x4a59_4243; // "JYBC"
pub const CONTRACT_VERSION: u16 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterAbiPolicy {
    Unknown,
    SnapshotOnlyNoImplicitGprInputs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtbProvenance {
    Unknown,
    /// Host parser fixture only. Never accepted by a non-test build.
    TestFixtureOnly,
    /// A future reviewed producer verified selection for the exact boot path.
    SelectedBootPathVerified,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evidence<T> {
    Unknown,
    Known(T),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionState {
    Unknown,
    Aarch64,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionLevel {
    Unknown,
    El0,
    El1,
    El2,
    El3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityState {
    Unknown,
    Secure,
    NonSecure,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuIdentity {
    Unknown,
    /// Affinity decoded from the architectural MPIDR_EL1 format.
    MpidrAffinity(u64),
    /// An explicitly versioned loader-defined identity value.
    HandoffDefined(u64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DaifState {
    Unknown,
    AllMasked,
    PartiallyUnmasked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmuState {
    Unknown,
    Off,
    OnWithDeclaredProfile,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheState {
    Unknown,
    Off,
    On,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoherencyAssumption {
    Unknown,
    ExplicitlyCoherent,
    CleanedToPointOfCoherency,
    NotRequiredWithCachesOff,
}

/// A fixed, explicit set of system-register facts. Bits are defined below;
/// unknown bits are rejected. Values are host inputs, not register reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemRegisterSnapshot {
    pub access_allowed: u16,
    pub current_el: Evidence<u64>,
    pub daif: Evidence<u64>,
    pub sctlr: Evidence<u64>,
    pub vbar: Evidence<u64>,
    pub cpacr: Evidence<u64>,
    pub mpidr: Evidence<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemRegisterPolicy {
    Unknown,
    Captured(SystemRegisterSnapshot),
}

pub const SYSREG_CURRENT_EL: u16 = 1 << 0;
pub const SYSREG_DAIF: u16 = 1 << 1;
pub const SYSREG_SCTLR: u16 = 1 << 2;
pub const SYSREG_VBAR: u16 = 1 << 3;
pub const SYSREG_CPACR: u16 = 1 << 4;
pub const SYSREG_MPIDR: u16 = 1 << 5;
const SYSREG_KNOWN_MASK: u16 =
    SYSREG_CURRENT_EL | SYSREG_DAIF | SYSREG_SCTLR | SYSREG_VBAR | SYSREG_CPACR | SYSREG_MPIDR;
const DAIF_MASK_BITS: u64 = 0x3c0;
const SCTLR_M_BIT: u64 = 1 << 0;
const SCTLR_C_BIT: u64 = 1 << 2;
const SCTLR_I_BIT: u64 = 1 << 12;
const CPACR_FPEN_MASK: u64 = 0b11 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FpAsimdState {
    Unknown,
    DisabledAndUnused,
    EnabledAndStateKnown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecondaryCpuState {
    Unknown,
    Parked,
    ProfileDefined,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsciPolicy {
    Unknown,
    NotUsedSingleCore,
    SmcContractKnown,
    HvcContractKnown,
}

/// Policy profile identifiers supported by this host validator.
///
/// `CandidateEl1NonSecureMmuOffScalarSingleCore` is only a candidate contract
/// policy. It is not a Joyeuse-supported or firmware-observed profile. No
/// production evidence producer can select it in this worktree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HandoffProfile {
    CandidateEl1NonSecureMmuOffScalarSingleCore,
    Unsupported(u32),
}

#[derive(Debug)]
struct DtbInput<'a> {
    logical_address: u64,
    bytes: &'a [u8],
}

/// Private snapshot: external production callers can construct only `unknown`.
/// `N` and `R` are the M3-A fixed-capacity map bounds, not hardware facts.
#[derive(Debug)]
pub struct BootContractSnapshot<'a, 'm, const N: usize, const R: usize> {
    snapshot_magic: u32,
    snapshot_version: u16,
    snapshot_length: u16,
    selected_profile: Option<HandoffProfile>,
    entry_address: Evidence<u64>,
    payload_region: Option<PhysRange>,
    execution_state: ExecutionState,
    exception_level: ExceptionLevel,
    security_state: SecurityState,
    cpu_identity: CpuIdentity,
    register_abi: RegisterAbiPolicy,
    stack: Option<StackLayout>,
    vbar: Evidence<u64>,
    daif: DaifState,
    mmu: MmuState,
    dcache: CacheState,
    icache: CacheState,
    system_register_policy: SystemRegisterPolicy,
    coherency: CoherencyAssumption,
    fp_asimd: FpAsimdState,
    dtb: Option<DtbInput<'a>>,
    dtb_provenance: DtbProvenance,
    memory_map: Option<&'m MemoryMap<N, R>>,
    allocation_requested: bool,
    allocation_range: Option<PhysRange>,
    secondary_cpus: SecondaryCpuState,
    psci: PsciPolicy,
}

impl<'a, 'm, const N: usize, const R: usize> BootContractSnapshot<'a, 'm, N, R> {
    pub const fn unknown() -> Self {
        Self {
            snapshot_magic: 0,
            snapshot_version: 0,
            snapshot_length: 0,
            selected_profile: None,
            entry_address: Evidence::Unknown,
            payload_region: None,
            execution_state: ExecutionState::Unknown,
            exception_level: ExceptionLevel::Unknown,
            security_state: SecurityState::Unknown,
            cpu_identity: CpuIdentity::Unknown,
            register_abi: RegisterAbiPolicy::Unknown,
            stack: None,
            vbar: Evidence::Unknown,
            daif: DaifState::Unknown,
            mmu: MmuState::Unknown,
            dcache: CacheState::Unknown,
            icache: CacheState::Unknown,
            system_register_policy: SystemRegisterPolicy::Unknown,
            coherency: CoherencyAssumption::Unknown,
            fp_asimd: FpAsimdState::Unknown,
            dtb: None,
            dtb_provenance: DtbProvenance::Unknown,
            memory_map: None,
            allocation_requested: false,
            allocation_range: None,
            secondary_cpus: SecondaryCpuState::Unknown,
            psci: PsciPolicy::Unknown,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContractError {
    InvalidSnapshotMagic,
    UnsupportedSnapshotVersion,
    InvalidSnapshotLength,
    UnknownProfile,
    UnsupportedProfile,
    ProfileMismatch,
    UnknownRegisterAbi,
    UnknownEntryAddress,
    MisalignedEntryAddress,
    MissingPayloadRegion,
    EntryOutsidePayloadRegion,
    InvalidPayloadOwnership(MemoryError),
    UnknownExecutionState,
    UnsupportedExecutionState,
    UnknownExceptionLevel,
    UnsupportedExceptionLevel,
    UnknownSecurityState,
    UnknownCpuIdentity,
    UnsupportedCpuIdentityEncoding,
    MissingStack,
    InvalidStack(StackError),
    UnknownVbar,
    MisalignedVbar,
    MissingVectorRegion,
    InvalidVectorOwnership(MemoryError),
    UnknownDaif,
    InterruptsNotMasked,
    UnknownMmu,
    UnknownDcache,
    UnknownIcache,
    UnknownSystemRegisterPolicy,
    UnknownSystemRegisterValue,
    InvalidSystemRegisterPolicy,
    UnknownCoherency,
    UnknownFpAsimdState,
    MissingDtb,
    UnknownDtbProvenance,
    TestDtbProvenanceInProduction,
    InvalidDtb(DtbError),
    MissingMemoryMap,
    AllocationOwnershipUnavailable,
    AllocationOwnershipInvalid(MemoryError),
    UnknownSecondaryCpuState,
    UnknownPsciPolicy,
}

#[derive(Debug)]
pub struct ValidatedContract<'a> {
    profile: HandoffProfile,
    dtb: DtbProof<'a>,
    stack: ValidatedStack,
}

impl<'a> ValidatedContract<'a> {
    pub const fn profile(&self) -> HandoffProfile {
        self.profile
    }

    pub fn dtb(&self) -> &DtbProof<'a> {
        &self.dtb
    }

    pub const fn stack(&self) -> ValidatedStack {
        self.stack
    }
}

fn validate_profile<const N: usize, const R: usize>(
    snapshot: &BootContractSnapshot<'_, '_, N, R>,
) -> Result<HandoffProfile, ContractError> {
    let profile = snapshot
        .selected_profile
        .ok_or(ContractError::UnknownProfile)?;
    match profile {
        HandoffProfile::CandidateEl1NonSecureMmuOffScalarSingleCore => {
            if snapshot.execution_state == ExecutionState::Unknown {
                return Err(ContractError::UnknownExecutionState);
            }
            if snapshot.execution_state != ExecutionState::Aarch64 {
                return Err(ContractError::UnsupportedExecutionState);
            }
            if snapshot.exception_level == ExceptionLevel::Unknown {
                return Err(ContractError::UnknownExceptionLevel);
            }
            if snapshot.exception_level != ExceptionLevel::El1 {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.security_state == SecurityState::Unknown {
                return Err(ContractError::UnknownSecurityState);
            }
            if snapshot.security_state != SecurityState::NonSecure {
                return Err(ContractError::ProfileMismatch);
            }
            match snapshot.cpu_identity {
                CpuIdentity::Unknown => return Err(ContractError::UnknownCpuIdentity),
                CpuIdentity::MpidrAffinity(_) => {}
                CpuIdentity::HandoffDefined(_) => {
                    return Err(ContractError::UnsupportedCpuIdentityEncoding)
                }
            }
            if snapshot.register_abi == RegisterAbiPolicy::Unknown {
                return Err(ContractError::UnknownRegisterAbi);
            }
            if snapshot.register_abi != RegisterAbiPolicy::SnapshotOnlyNoImplicitGprInputs {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.daif == DaifState::Unknown {
                return Err(ContractError::UnknownDaif);
            }
            if snapshot.daif != DaifState::AllMasked {
                return Err(ContractError::InterruptsNotMasked);
            }
            if snapshot.mmu == MmuState::Unknown {
                return Err(ContractError::UnknownMmu);
            }
            if snapshot.mmu != MmuState::Off {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.dcache == CacheState::Unknown {
                return Err(ContractError::UnknownDcache);
            }
            if snapshot.dcache != CacheState::Off {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.icache == CacheState::Unknown {
                return Err(ContractError::UnknownIcache);
            }
            if snapshot.icache != CacheState::Off {
                return Err(ContractError::ProfileMismatch);
            }
            let required = SYSREG_CURRENT_EL
                | SYSREG_DAIF
                | SYSREG_SCTLR
                | SYSREG_VBAR
                | SYSREG_CPACR
                | SYSREG_MPIDR;
            match snapshot.system_register_policy {
                SystemRegisterPolicy::Unknown => {
                    return Err(ContractError::UnknownSystemRegisterPolicy)
                }
                SystemRegisterPolicy::Captured(registers) => {
                    if registers.access_allowed & !SYSREG_KNOWN_MASK != 0
                        || registers.access_allowed & required != required
                    {
                        return Err(ContractError::InvalidSystemRegisterPolicy);
                    }
                    let current_el = known_register(registers.current_el)?;
                    let daif = known_register(registers.daif)?;
                    let sctlr = known_register(registers.sctlr)?;
                    let vbar_register = known_register(registers.vbar)?;
                    let cpacr = known_register(registers.cpacr)?;
                    let mpidr = known_register(registers.mpidr)?;
                    if current_el != 0x4
                        || daif & DAIF_MASK_BITS != DAIF_MASK_BITS
                        || sctlr & (SCTLR_M_BIT | SCTLR_C_BIT | SCTLR_I_BIT) != 0
                        || cpacr & CPACR_FPEN_MASK != 0
                        || snapshot.daif != DaifState::AllMasked
                        || snapshot.mmu != MmuState::Off
                        || snapshot.dcache != CacheState::Off
                        || snapshot.icache != CacheState::Off
                        || snapshot.fp_asimd != FpAsimdState::DisabledAndUnused
                        || snapshot.vbar != Evidence::Known(vbar_register)
                        || !matches!(snapshot.cpu_identity, CpuIdentity::MpidrAffinity(value) if value == mpidr)
                    {
                        return Err(ContractError::ProfileMismatch);
                    }
                }
            }
            if snapshot.coherency == CoherencyAssumption::Unknown {
                return Err(ContractError::UnknownCoherency);
            }
            if snapshot.coherency != CoherencyAssumption::NotRequiredWithCachesOff {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.fp_asimd == FpAsimdState::Unknown {
                return Err(ContractError::UnknownFpAsimdState);
            }
            if snapshot.fp_asimd != FpAsimdState::DisabledAndUnused {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.secondary_cpus == SecondaryCpuState::Unknown {
                return Err(ContractError::UnknownSecondaryCpuState);
            }
            if snapshot.secondary_cpus != SecondaryCpuState::Parked {
                return Err(ContractError::ProfileMismatch);
            }
            if snapshot.psci == PsciPolicy::Unknown {
                return Err(ContractError::UnknownPsciPolicy);
            }
            if snapshot.psci != PsciPolicy::NotUsedSingleCore {
                return Err(ContractError::ProfileMismatch);
            }
        }
        HandoffProfile::Unsupported(_) => return Err(ContractError::UnsupportedProfile),
    }
    Ok(profile)
}

fn known_register(value: Evidence<u64>) -> Result<u64, ContractError> {
    match value {
        Evidence::Unknown => Err(ContractError::UnknownSystemRegisterValue),
        Evidence::Known(value) => Ok(value),
    }
}

/// Validates bytes and immutable host metadata only. It performs no hardware
/// access, allocation, state change, device initialization or payload execution.
/// The result cannot be obtained until M3-A's own allocator proof gate accepts
/// the payload, stack and vector ranges. That gate currently has no producer and
/// therefore returns `OwnershipEvidenceUnavailable` for otherwise valid ranges.
pub fn validate<'a, 'm, const N: usize, const R: usize>(
    snapshot: &BootContractSnapshot<'a, 'm, N, R>,
) -> Result<ValidatedContract<'a>, ContractError> {
    if snapshot.snapshot_magic != CONTRACT_MAGIC {
        return Err(ContractError::InvalidSnapshotMagic);
    }
    if snapshot.snapshot_version != CONTRACT_VERSION {
        return Err(ContractError::UnsupportedSnapshotVersion);
    }
    if usize::from(snapshot.snapshot_length) != core::mem::size_of_val(snapshot) {
        return Err(ContractError::InvalidSnapshotLength);
    }
    let profile = validate_profile(snapshot)?;
    let entry = match snapshot.entry_address {
        Evidence::Unknown => return Err(ContractError::UnknownEntryAddress),
        Evidence::Known(value) if value & 3 != 0 => {
            return Err(ContractError::MisalignedEntryAddress)
        }
        Evidence::Known(value) => value,
    };
    let payload = snapshot
        .payload_region
        .ok_or(ContractError::MissingPayloadRegion)?;
    if entry < payload.base()
        || entry
            >= payload
                .end_exclusive()
                .ok_or(ContractError::InvalidPayloadOwnership(
                    MemoryError::AddressOverflow,
                ))?
    {
        return Err(ContractError::EntryOutsidePayloadRegion);
    }
    let stack = validate_stack_geometry(snapshot.stack.ok_or(ContractError::MissingStack)?)
        .map_err(ContractError::InvalidStack)?;
    let vbar = match snapshot.vbar {
        Evidence::Unknown => return Err(ContractError::UnknownVbar),
        Evidence::Known(value) if value & 0x7ff != 0 => return Err(ContractError::MisalignedVbar),
        Evidence::Known(value) => value,
    };
    let vector_range =
        PhysRange::new(vbar, 0x800).map_err(ContractError::InvalidVectorOwnership)?;
    let dtb_input = snapshot.dtb.as_ref().ok_or(ContractError::MissingDtb)?;
    match snapshot.dtb_provenance {
        DtbProvenance::Unknown => return Err(ContractError::UnknownDtbProvenance),
        DtbProvenance::TestFixtureOnly if !cfg!(test) => {
            return Err(ContractError::TestDtbProvenanceInProduction)
        }
        DtbProvenance::TestFixtureOnly | DtbProvenance::SelectedBootPathVerified => {}
    }
    let dtb = validate_dtb(dtb_input.logical_address, dtb_input.bytes)
        .map_err(ContractError::InvalidDtb)?;
    let map = snapshot.memory_map.ok_or(ContractError::MissingMemoryMap)?;

    // Use M3-A's authority directly. There is deliberately no B3-side proof
    // token and no positive production path while M3-A lacks a proof producer.
    map.check_allocatable(payload)
        .map_err(ContractError::InvalidPayloadOwnership)?;
    map.check_allocatable(stack.range())
        .map_err(|error| ContractError::InvalidStack(StackError::Memory(error)))?;
    map.check_allocatable(vector_range)
        .map_err(ContractError::InvalidVectorOwnership)?;
    if snapshot.allocation_requested {
        let range = snapshot
            .allocation_range
            .ok_or(ContractError::AllocationOwnershipUnavailable)?;
        map.check_allocatable(range)
            .map_err(ContractError::AllocationOwnershipInvalid)?;
    }
    Ok(ValidatedContract {
        profile,
        dtb,
        stack,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory_model::{MemoryRegion, Provenance};

    fn dtb() -> Vec<u8> {
        let strings = b"compatible\0";
        let compat = b"xiaomi,joyeuse\0qcom,sm7125\0";
        let mut structure = Vec::new();
        structure.extend_from_slice(&1u32.to_be_bytes());
        structure.extend_from_slice(&[0; 4]);
        structure.extend_from_slice(&3u32.to_be_bytes());
        structure.extend_from_slice(&(compat.len() as u32).to_be_bytes());
        structure.extend_from_slice(&0u32.to_be_bytes());
        structure.extend_from_slice(compat);
        while structure.len() & 3 != 0 {
            structure.push(0);
        }
        structure.extend_from_slice(&2u32.to_be_bytes());
        structure.extend_from_slice(&9u32.to_be_bytes());
        let structure_offset = 56usize;
        let strings_offset = structure_offset + structure.len();
        let total = strings_offset + strings.len();
        let mut bytes = vec![0u8; total];
        let mut put = |at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
        };
        put(0, 0xd00d_feed);
        put(4, total as u32);
        put(8, structure_offset as u32);
        put(12, strings_offset as u32);
        put(16, 40);
        put(20, 17);
        put(24, 16);
        put(32, strings.len() as u32);
        put(36, structure.len() as u32);
        drop(put);
        bytes[structure_offset..strings_offset].copy_from_slice(&structure);
        bytes[strings_offset..].copy_from_slice(strings);
        bytes
    }

    fn candidate_snapshot<'a, 'm>(
        bytes: &'a [u8],
        map: &'m MemoryMap<4, 4>,
    ) -> BootContractSnapshot<'a, 'm, 4, 4> {
        BootContractSnapshot {
            snapshot_magic: CONTRACT_MAGIC,
            snapshot_version: CONTRACT_VERSION,
            snapshot_length: core::mem::size_of::<BootContractSnapshot<'a, 'm, 4, 4>>() as u16,
            selected_profile: Some(HandoffProfile::CandidateEl1NonSecureMmuOffScalarSingleCore),
            entry_address: Evidence::Known(0x8000),
            payload_region: Some(PhysRange::new(0x8000, 0x1000).unwrap()),
            execution_state: ExecutionState::Aarch64,
            exception_level: ExceptionLevel::El1,
            security_state: SecurityState::NonSecure,
            cpu_identity: CpuIdentity::MpidrAffinity(0),
            register_abi: RegisterAbiPolicy::SnapshotOnlyNoImplicitGprInputs,
            stack: Some(StackLayout {
                base: 0x2000,
                size: 0x1000,
                sp: 0x3000,
                growth: crate::contract_memory::StackGrowth::Down,
            }),
            vbar: Evidence::Known(0x4000),
            daif: DaifState::AllMasked,
            mmu: MmuState::Off,
            dcache: CacheState::Off,
            icache: CacheState::Off,
            system_register_policy: SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
                access_allowed: SYSREG_KNOWN_MASK,
                current_el: Evidence::Known(0x4),
                daif: Evidence::Known(DAIF_MASK_BITS),
                sctlr: Evidence::Known(0),
                vbar: Evidence::Known(0x4000),
                cpacr: Evidence::Known(0),
                mpidr: Evidence::Known(0),
            }),
            coherency: CoherencyAssumption::NotRequiredWithCachesOff,
            fp_asimd: FpAsimdState::DisabledAndUnused,
            dtb: Some(DtbInput {
                logical_address: 0x1000,
                bytes,
            }),
            dtb_provenance: DtbProvenance::TestFixtureOnly,
            memory_map: Some(map),
            allocation_requested: false,
            allocation_range: None,
            secondary_cpus: SecondaryCpuState::Parked,
            psci: PsciPolicy::NotUsedSingleCore,
        }
    }

    #[test]
    fn unknown_snapshot_rejects_and_missing_profile_is_not_defaulted() {
        assert_eq!(
            validate(&BootContractSnapshot::<4, 4>::unknown()).err(),
            Some(ContractError::InvalidSnapshotMagic)
        );
        let bytes = dtb();
        let map = MemoryMap::<4, 4>::new();
        let mut snapshot = candidate_snapshot(&bytes, &map);
        snapshot.selected_profile = None;
        assert_eq!(
            validate(&snapshot).err(),
            Some(ContractError::UnknownProfile)
        );
        snapshot.selected_profile = Some(HandoffProfile::Unsupported(99));
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::UnsupportedProfile)
        );
    }

    #[test]
    fn profile_rejects_conflicting_state_and_incomplete_register_policy() {
        let bytes = dtb();
        let map = MemoryMap::<4, 4>::new();
        let mut snapshot = candidate_snapshot(&bytes, &map);
        assert_eq!(
            validate_profile(&snapshot),
            Ok(HandoffProfile::CandidateEl1NonSecureMmuOffScalarSingleCore)
        );
        snapshot.exception_level = ExceptionLevel::El2;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.security_state = SecurityState::Secure;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.mmu = MmuState::OnWithDeclaredProfile;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.cpu_identity = CpuIdentity::HandoffDefined(0);
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::UnsupportedCpuIdentityEncoding)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.dcache = CacheState::On;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.icache = CacheState::On;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.coherency = CoherencyAssumption::ExplicitlyCoherent;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.fp_asimd = FpAsimdState::EnabledAndStateKnown;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.secondary_cpus = SecondaryCpuState::ProfileDefined;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.psci = PsciPolicy::HvcContractKnown;
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot = candidate_snapshot(&bytes, &map);
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Unknown,
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::UnknownSystemRegisterValue)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK | (1 << 15),
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Known(0x4000),
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::InvalidSystemRegisterPolicy)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS & !(1 << 7)),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Known(0x4000),
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Known(0x4800),
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK & !SYSREG_CPACR,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Known(0x4000),
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::InvalidSystemRegisterPolicy)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(SCTLR_M_BIT),
            vbar: Evidence::Known(0x4000),
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Known(0x4000),
            cpacr: Evidence::Known(1 << 20),
            mpidr: Evidence::Known(0),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
        snapshot.system_register_policy = SystemRegisterPolicy::Captured(SystemRegisterSnapshot {
            access_allowed: SYSREG_KNOWN_MASK,
            current_el: Evidence::Known(0x4),
            daif: Evidence::Known(DAIF_MASK_BITS),
            sctlr: Evidence::Known(0),
            vbar: Evidence::Known(0x4000),
            cpacr: Evidence::Known(0),
            mpidr: Evidence::Known(1),
        });
        assert_eq!(
            validate_profile(&snapshot),
            Err(ContractError::ProfileMismatch)
        );
    }

    #[test]
    fn exact_m3a_map_gate_denies_without_allocator_ownership_evidence() {
        let bytes = dtb();
        let mut map = MemoryMap::<4, 4>::new();
        map.add_region(MemoryRegion::new(
            PhysRange::new(0x1000, 0x9000).unwrap(),
            Provenance::DeviceObserved,
        ))
        .unwrap();
        let snapshot = candidate_snapshot(&bytes, &map);
        assert_eq!(
            validate(&snapshot).err(),
            Some(ContractError::InvalidPayloadOwnership(
                MemoryError::OwnershipEvidenceUnavailable
            ))
        );
    }

    #[test]
    fn stack_geometry_does_not_substitute_for_m3a_ownership() {
        let bytes = dtb();
        let mut map = MemoryMap::<4, 4>::new();
        map.add_region(MemoryRegion::new(
            PhysRange::new(0x1000, 0x9000).unwrap(),
            Provenance::FirmwareLiveFdt,
        ))
        .unwrap();
        let snapshot = candidate_snapshot(&bytes, &map);
        let stack = validate_stack_geometry(snapshot.stack.unwrap()).unwrap();
        assert_eq!(stack.sp(), 0x3000);
        assert_eq!(
            map.check_allocatable(stack.range()),
            Err(MemoryError::OwnershipEvidenceUnavailable)
        );
    }
}
