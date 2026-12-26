//! SM8250 (Snapdragon 870 / `kona`) platform drivers.
//!
//! * [`geni_spi`] - Qualcomm GENI serial-engine SPI master (QUPv3), polled
//!   FIFO mode, register offsets from mainline Linux v6.12.
//! * [`tlmm`] - TLMM GPIO subset (mux/pull/drive, input/output, interrupts).
//! * [`tsens`] - read-only Qualcomm TSENS v2 temperature sensor.
//! * [`rng`] - the hardware random generator, read-only but for its clock vote.
//! * [`epss`] - read-only Qualcomm EPSS CPU frequency observer.
//! * [`ufs_probe`] - read-only alioth UFSHCI handoff snapshot.
//!
//! `no_std`, no allocation. The crates deliberately leave clocks, interconnect
//! votes and regulators to the platform: see `docs/input.md` for the alioth
//! bring-up blocker.

#![no_std]

#[cfg(test)]
extern crate std;

pub mod epss;
pub mod gcc;
pub mod geni_spi;
pub mod mmio;
pub mod rng;
pub mod rpmh;
pub mod tlmm;
pub mod tsens;
pub mod ufs;
pub mod ufs_probe;
