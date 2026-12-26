use std::io::Read;
fn main() -> Result<(), String> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("pass the path to a captured DTB")?;
    let mut blob = Vec::new();
    std::fs::File::open(path)
        .and_then(|file| file.take(16 * 1024 * 1024).read_to_end(&mut blob))
        .map_err(|e| e.to_string())?;
    let info = platform_joyeuse::inventory::inspect(&blob).map_err(|e| format!("{e:?}"))?;
    println!("board=joyeuse ram_banks={} fixed_reservations={} dynamic_reservations={} boot_status=unverified",info.banks().len(),info.reservations().len(),info.dynamic_reservations);
    for (label, regions) in [("ram", info.banks()), ("reservation", info.reservations())] {
        for r in regions {
            println!("{label} {:#x}..{:#x}", r.base, r.end)
        }
    }
    Ok(())
}
