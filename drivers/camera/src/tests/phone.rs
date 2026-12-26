//! The phone's own module files, which are not in the repository:
//! `BMLLM_PHONE_FILES=DIR cargo test -p camera -- --ignored phone`. Nothing of
//! them is printed, and the tables made of them are removed.

use std::path::PathBuf;
use std::process::Command;

use super::run::frames_of;
use super::sim::Sim;
use crate::mem::Layout;
use crate::sensor::Sensor;
use crate::table::Table;

#[test]
#[ignore = "needs the phone's own files"]
fn phone_modules_convert_parse_and_run_on_the_simulated_phone() {
    let files = PathBuf::from(std::env::var_os("BMLLM_PHONE_FILES").expect("BMLLM_PHONE_FILES"));
    let tool = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tools/phase37/camtable.py"
    );
    let out = std::env::temp_dir().join(std::format!("camtables-{}", std::process::id()));
    std::fs::create_dir_all(&out).expect("a folder");
    let mut failed = std::vec::Vec::new();
    for (sensor, word, module) in [
        (Sensor::Wide, "wide", "sunny_imx582_wide"),
        (Sensor::Ultra, "ultra", "ofilm_imx355_ultra"),
        (Sensor::Front, "front", "ofilm_s5k3t2_front"),
        (Sensor::Macro, "macro", "sunny_s5k5e9yx04_macro"),
    ] {
        let module = files.join(std::format!(
            "camera/com.qti.sensormodule.alioth_{module}.bin"
        ));
        let table = out.join(word);
        let made = Command::new("python3")
            .args(["-I", "-B", tool, "--sensor", word])
            .args([&module, &table])
            .output()
            .expect("python3");
        if !made.status.success() {
            failed.push((word, "the tool"));
            continue;
        }
        let bytes = std::fs::read(&table).expect("the table");
        let Ok(table) = Table::parse(&bytes, sensor) else {
            failed.push((word, "the parser"));
            continue;
        };
        // The driver picks the mode with the fewest pixels.
        let mode = table
            .modes
            .iter()
            .min_by_key(|m| u32::from(m.width) * u32::from(m.height))
            .expect("a mode");
        if Layout::new(mode.width.into(), mode.height.into()).is_err() {
            failed.push((word, "the frame's size"));
            continue;
        }
        let mut sim = Sim::new(sensor);
        sim.memory = super::sim::Buffer::new();
        sim.picture = std::vec![0x40; Layout::new(mode.width.into(), mode.height.into())
            .expect("fits")
            .frame as usize];
        let before = sim.state();
        let (sim, got) = frames_of(sim, sensor, &table);
        if got.is_err()
            || sim.state() != before
            || sim.anything_powered() != (sensor == Sensor::Macro)
        {
            std::println!("{word}: {got:?}");
            failed.push((word, "the simulated run"));
        }
    }
    std::fs::remove_dir_all(&out).expect("removed");
    assert!(failed.is_empty(), "{failed:?}");
}
