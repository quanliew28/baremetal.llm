//! Interpret only the inventory collected by tools/phase40/inventory.sh.
use platform_api::board::Inventory;
fn main() -> Result<(), String> {
    let fields: Vec<_> = std::env::args().skip(1).collect();
    let [product, platform, present, online, kib] = fields.as_slice() else {
        return Err("expected product platform present online MemTotalKiB".into());
    };
    let info = Inventory::android(
        product,
        platform,
        present,
        online,
        kib.parse().map_err(|_| "invalid memory")?,
    )
    .map_err(|e| format!("{e:?}"))?;
    println!(
        "board={} platform={} soc_family={} present={} online={} linux_bytes={} evidence=android",
        info.board.name(),
        info.board.platform(),
        info.board.soc(),
        info.present_count(),
        info.online_count(),
        info.linux_bytes
    );
    Ok(())
}
