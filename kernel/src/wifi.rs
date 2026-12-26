//! `bmllm.wifi_step=0..7`: the Wi-Fi chip's PCIe link in steps, each saying
//! what it will touch before it does. Without the word nothing happens.
//!
//! 0 look (reads of pins and clocks); 1 power, link and chip ID; 2 BAR and MHI
//! registers; 3 confined to its memory and bus master; 4 its firmware started
//! (an image with `alioth-wifi-fw`); 5 the radio on, listening only, for
//! `bmllm.wifi_country=`; 6 the whole radio on, one scan and off, twice;
//! 7 a join with an access point that does not exist, up to its first frame.
//! Nothing is joined. Each step puts back all but the supplies.

use platform_alioth::wifi;

/// Each line reaches the computer before the next step is taken (at most 0.1 s
/// for one), so that the last line seen is where a hang was.
fn say(line: core::fmt::Arguments<'_>) {
    println!("BMLLM: wifi {}", line);
    platform_alioth::usb::flush(1_920_000);
}

/// The value of `name=` in the boot words.
fn word<'a>(bootargs: Option<&'a str>, name: &str) -> Option<&'a str> {
    bootargs
        .unwrap_or("")
        .split_whitespace()
        .find_map(|t| t.strip_prefix(name)?.strip_prefix('='))
}

pub fn boot(bootargs: Option<&str>) {
    let Some(step) = word(bootargs, "bmllm.wifi_step") else {
        return;
    };
    // The country the owner gave, two capital letters.
    let country = word(bootargs, "bmllm.wifi_country")
        .and_then(|c| <[u8; 2]>::try_from(c.as_bytes()).ok())
        .filter(|c| c.iter().all(u8::is_ascii_uppercase));
    match step.parse::<u8>() {
        Ok(step @ 0..=5) => {
            let _long = platform_alioth::failsafe::long_step();
            wifi::run(step, country, &mut say);
        }
        Ok(step @ 6..=7) => {
            let _long = platform_alioth::failsafe::long_step();
            wifi::restart(step, country, say);
        }
        _ => println!("BMLLM: wifi_step not understood: {}", step),
    }
}
