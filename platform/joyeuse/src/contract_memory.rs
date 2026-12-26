//! Stack geometry for host-side boot-contract validation.
//!
//! This module deliberately defines no memory map and no ownership token.
//! Physical range and allocator authority come from M3-A's `memory_model`;
//! its `MemoryMap::check_allocatable` remains the only allocation gate.

use crate::memory_model::{MemoryError, PhysRange};

pub const STACK_ALIGNMENT: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackGrowth {
    Down,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StackLayout {
    pub base: u64,
    pub size: u64,
    pub sp: u64,
    pub growth: StackGrowth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackError {
    Memory(MemoryError),
    MisalignedSp,
    SpOutsideStack,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedStack {
    range: PhysRange,
    sp: u64,
    growth: StackGrowth,
}

impl ValidatedStack {
    pub const fn range(self) -> PhysRange {
        self.range
    }

    pub const fn sp(self) -> u64 {
        self.sp
    }

    pub const fn growth(self) -> StackGrowth {
        self.growth
    }
}

/// Checks stack arithmetic and ABI geometry only. The caller must separately
/// pass the resulting range to M3-A `MemoryMap::check_allocatable`; geometry
/// never establishes memory ownership.
pub fn validate_stack_geometry(stack: StackLayout) -> Result<ValidatedStack, StackError> {
    let range = PhysRange::new(stack.base, stack.size).map_err(StackError::Memory)?;
    if stack.sp & (STACK_ALIGNMENT - 1) != 0 {
        return Err(StackError::MisalignedSp);
    }
    let end = range
        .end_exclusive()
        .ok_or(StackError::Memory(MemoryError::AddressOverflow))?;
    if stack.sp < range.base() || stack.sp > end {
        return Err(StackError::SpOutsideStack);
    }
    Ok(ValidatedStack {
        range,
        sp: stack.sp,
        growth: stack.growth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_downward_stack_geometry_without_claiming_ownership() {
        let stack = validate_stack_geometry(StackLayout {
            base: 0x2000,
            size: 0x1000,
            sp: 0x3000,
            growth: StackGrowth::Down,
        })
        .unwrap();
        assert_eq!(stack.range().base(), 0x2000);
        assert_eq!(stack.sp(), 0x3000);
    }

    #[test]
    fn rejects_zero_overflow_misaligned_and_out_of_bounds_stack() {
        assert_eq!(
            validate_stack_geometry(StackLayout {
                base: 0x2000,
                size: 0,
                sp: 0x2000,
                growth: StackGrowth::Down,
            }),
            Err(StackError::Memory(MemoryError::EmptyRange))
        );
        assert_eq!(
            validate_stack_geometry(StackLayout {
                base: u64::MAX - 7,
                size: 16,
                sp: u64::MAX - 7,
                growth: StackGrowth::Down,
            }),
            Err(StackError::Memory(MemoryError::AddressOverflow))
        );
        assert_eq!(
            validate_stack_geometry(StackLayout {
                base: 0x2000,
                size: 0x1000,
                sp: 0x2008,
                growth: StackGrowth::Down,
            }),
            Err(StackError::MisalignedSp)
        );
        assert_eq!(
            validate_stack_geometry(StackLayout {
                base: 0x2000,
                size: 0x1000,
                sp: 0x4000,
                growth: StackGrowth::Down,
            }),
            Err(StackError::SpOutsideStack)
        );
    }
}
