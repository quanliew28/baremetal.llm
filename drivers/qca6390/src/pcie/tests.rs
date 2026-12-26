use std::string::{String, ToString};
use std::vec::Vec;

use super::*;
use crate::sim::pcie::{Faults, Ram, Sim, ARENA};

fn ram() -> Ram {
    Ram(std::vec![0xaa; 0x1_0000])
}

/// What must be as before once the link is stopped: GCC and the two pins of
/// the controller.
fn kept(sim: &Sim) -> Vec<(u32, u32)> {
    let mut at = std::vec![GCC + 0x52008, GCC + 0x6b004, pin(CLKREQ), pin(WAKE)];
    at.extend([GCC + 0x6b038 + 4, GCC + 0x6f014 + 4]);
    at.extend(BRANCHES.map(|o| GCC + o));
    at.extend(GATING.map(|(o, _)| GCC + o));
    at.extend(RESETS.map(|o| GCC + o));
    at.into_iter()
        .map(|a| (a, sim.reg(a) & 0x7fff_ffff))
        .collect()
}

fn chip_off(sim: &Sim) {
    assert_eq!(sim.reg(pin_io(PERST)) & 2, 0, "PERST");
    assert_eq!(sim.reg(pin_io(WLAN_EN)) & 2, 0, "WLAN_EN");
    assert!(!sim.confined);
    assert!(sim.violations.is_empty(), "{:?}", sim.violations);
}

fn steps(sim: &mut Sim, step: u8) -> (Result<(), Error>, String) {
    let mut said = String::new();
    let result = run(sim, &mut ram(), step, &mut |line| {
        said.push_str(&line.to_string());
        said.push('\n');
    });
    (result, said)
}

#[test]
fn look_writes_nothing() {
    let mut sim = Sim::new(Faults::default());
    let (result, said) = steps(&mut sim, 0);
    assert_eq!(result, Ok(()));
    assert!(sim.writes.is_empty() && sim.supplies.is_empty());
    assert!(said.contains("gcc gdsc: 0x222001"));
}

#[test]
fn every_step_runs_and_puts_back() {
    for step in 1..=3 {
        let mut sim = Sim::new(Faults::default());
        let before = kept(&sim);
        let (result, said) = steps(&mut sim, step);
        assert_eq!(result, Ok(()), "step {step}: {said}");
        assert_eq!(kept(&sim), before, "step {step}");
        chip_off(&sim);
        assert!(said.contains("ID 0x110117cb"));
        assert_eq!(said.contains("mhi: MHIREGLEN 0x100"), step >= 2);
        assert_eq!(said.contains("wlaon: 0x6 then 0x2"), step >= 2);
        assert_eq!(sim.reg(PHY + PHY_POWER), 0);
    }
}

#[test]
fn votes_and_table_are_the_phones() {
    let mut sim = Sim::new(Faults::default());
    let link = Link::start(&mut sim).unwrap();
    assert_eq!(sim.supplies["smpa6"], 950);
    assert_eq!(sim.supplies["smpc8"], 1350);
    assert_eq!(sim.supplies.len(), 7);
    assert_eq!(sim.reg(PHY + 0x840), 3);
    assert_eq!(phy::SEQUENCE.len(), 99);
    assert_eq!(link.msi(), None);
}

#[test]
fn master_points_msi_into_the_arena_after_confining() {
    let mut sim = Sim::new(Faults::default());
    let mut link = Link::start(&mut sim).unwrap();
    assert_eq!(
        link.master(&mut sim, ARENA + 1, &mut |_| {}),
        Err(Error::State("the MSI address is not a word"))
    );
    link.master(&mut sim, ARENA + 0x40, &mut |_| {}).unwrap();
    assert_eq!(link.msi(), Some((ARENA + 0x40, MSI_DATA)));
    assert_eq!(sim.reg(CONF + 0x54), ARENA + 0x40);
    assert_eq!(sim.reg(CONF + 0x5c), MSI_DATA);
    assert_eq!(sim.reg(CONF + 0x60), 0);
    assert_eq!(sim.reg(CONF + 0x50) >> 16 & 0x71, 0x51);
    assert_eq!(sim.reg(CONF + 4) & 6, 6);
    // The stale entry went; the endpoint's is where its bus number hashes to.
    let slot = PARF + 0x2000 + 4 * bdf_slot(0x0100);
    assert_eq!(sim.reg(slot), 0x0100_0100);
    assert_eq!(sim.reg(PARF + 0x2004), 0);
    assert_eq!(sim.reg(PARF + 0x2c00) & 1, 0);
    link.stop(&mut sim);
    assert_eq!(sim.reg(CONF + 4) & 4, 0);
    assert_eq!(sim.reg(CONF + 0x50) >> 16 & 1, 0);
    chip_off(&sim);
}

#[test]
fn bdf_hash() {
    // CRC-8, polynomial 0x07, of "123456789" is 0xf4; two bytes here.
    assert_eq!(bdf_slot(0), 0);
    assert_eq!(bdf_slot(0x0001), 7);
    assert_eq!(bdf_slot(0x0100), 0x15);
}

#[test]
fn registers_above_the_window_go_through_it() {
    let mut sim = Sim::new(Faults::default());
    let mut link = Link::start(&mut sim).unwrap();
    sim.chip.insert(0x00a0_0004, 0x55);
    assert_eq!(link.read(&mut sim, 0x00a0_0004), 0x55);
    assert_eq!(sim.reg(BAR + 0x310c), 0x4000_0000 | 0x14);
    link.write(&mut sim, 0x01f8_0000, 7);
    assert_eq!(sim.chip[&0x01f8_0000], 7);
    link.write(&mut sim, 0x40, 9);
    assert_eq!(sim.reg(BAR + 0x40), 9);
    for bad in [CHIP_LIMIT, !0, 2] {
        assert_eq!(link.read(&mut sim, bad), !0);
    }
    link.stop(&mut sim);
    let writes = sim.writes.len();
    assert_eq!(link.read(&mut sim, 0x40), !0);
    link.write(&mut sim, 0x40, 1);
    assert_eq!(sim.writes.len(), writes);
    chip_off(&sim);
}

#[test]
fn every_surprise_stops_and_puts_back() {
    let none = Faults::default();
    let cases = [
        Faults {
            refuse_supply: Some("smpa4"),
            ..none
        },
        Faults {
            refuse_supply: Some("cx.lvl"),
            ..none
        },
        Faults {
            no_gdsc: true,
            ..none
        },
        Faults {
            no_phy: true,
            ..none
        },
        Faults {
            no_link: true,
            ..none
        },
        Faults {
            wrong_id: true,
            ..none
        },
        Faults {
            small_bar: true,
            ..none
        },
        Faults {
            refuse_confine: true,
            ..none
        },
        Faults {
            loop_caps: true,
            ..none
        },
        Faults {
            wlaon_stuck: true,
            ..none
        },
        Faults {
            smmu_fault: true,
            ..none
        },
    ];
    for faults in cases {
        let mut sim = Sim::new(faults);
        let before = kept(&sim);
        let (result, said) = steps(&mut sim, 3);
        assert!(result.is_err(), "{faults:?}: {said}");
        assert_eq!(kept(&sim), before, "{faults:?}");
        chip_off(&sim);
        assert_eq!(sim.reg(CONF + 4) & 4, 0, "{faults:?}");
    }
}

#[test]
fn errors_name_the_step() {
    let fail = |faults| steps(&mut Sim::new(faults), 3).0.unwrap_err();
    let none = Faults::default();
    assert_eq!(
        fail(Faults {
            refuse_supply: Some("ldoa5"),
            ..none
        }),
        Error::Supply("ldoa5")
    );
    assert_eq!(
        fail(Faults {
            no_phy: true,
            ..none
        }),
        Error::Timeout("the PHY")
    );
    assert_eq!(
        fail(Faults {
            no_link: true,
            ..none
        }),
        Error::Timeout("the link")
    );
    assert_eq!(
        fail(Faults {
            refuse_confine: true,
            ..none
        }),
        Error::NotConfined
    );
    assert_eq!(
        fail(Faults {
            smmu_fault: true,
            ..none
        }),
        Error::Fault {
            status: 2,
            address: 0x1234
        }
    );
}

#[test]
fn the_link_is_the_start_parts_registers() {
    fn through(link: &mut impl crate::LinkRegs, sim: &mut Sim, offset: u32) -> u32 {
        link.write(sim, offset, 0x77);
        link.read(sim, offset)
    }
    let mut sim = Sim::new(Faults::default());
    let mut link = Link::start(&mut sim).unwrap();
    for offset in [0x58, 0x01e0_4000, 0x01f8_0000] {
        assert_eq!(through(&mut link, &mut sim, offset), 0x77, "{offset:#x}");
    }
    link.stop(&mut sim);
    chip_off(&sim);
}
