# USB files: how the parts fit

Integration branch: `quanliew28/usb-files`. Start: the experimental commit `f08c646` on top of main `8227fe73`.
Nothing here is hardware tested until a report under this directory says so.

```text
browser page ─┐                          ┌─ RamVolume (files in memory)
WebDAV ───────┼─ web-chat ─ dyn Volume ──┤
touch screen ─┘   (kernel/src/web.rs)    └─ DiskVolume (FAT on a RAM disk) ◄─┐
model catalogue ─ read-only bytes ───────────────┘                           │ one owner
USB disk: DWC3 ─ usb_acm::msc::Bot ─ dyn BlockDevice ◄───────────────────────┘ at a time
```

## Rules for every part

- `no_std` + `alloc`, no new dependencies without the lead. No `unsafe` outside `platform/alioth/src/usb`.
- An allocation whose size a computer decides must be able to fail: `try_reserve_exact`, then an error.
- A whole file is never a request or response buffer. Offsets and sizes are `u64`.
- Main's behaviour with no new boot argument stays the same, byte for byte on the USB descriptors.
- Internal storage (UFS) stays read-only and is never reachable through any of this.
- Code style: that of the file; short plain-English comments that give reasons. Tests beside the code.

## `file_share::Volume`

Defined in `crates/file-share/src/lib.rs`; the lead changes it, workers ask. Writes go
`create` → `write_at`* → `commit` or `abort`; nothing sees a file before its commit. A sender that was cut off
asks for the progress and goes on.

RamVolume keeps each file's bytes in **one** allocation when its size is known, so a model can be used where it
lies, without a second copy. A file that is in use as a model is pinned: `Busy` for every change.

## `usb_acm::msc::Bot`

Bulk-only transport and SCSI, without hardware, allocation or `unsafe`:

```rust
pub enum Action { Receive { len: usize }, Send { len: usize }, Stall { input: bool, output: bool }, Wait }
impl Bot {
    pub fn new(config: Config) -> Self;               // max transfer, read_only, strings
    pub fn next(&mut self, disk: Option<&mut dyn BlockDevice>, buf: &mut [u8]) -> Action;
    pub fn received(&mut self, disk: Option<&mut dyn BlockDevice>, data: &[u8]);
    pub fn sent(&mut self);                           // the IN transfer is complete
    pub fn halt_cleared(&mut self, input: bool);      // CLEAR_FEATURE(ENDPOINT_HALT)
    pub fn reset(&mut self);                          // Bulk-Only Mass Storage Reset
    pub fn bus_reset(&mut self);
    pub fn medium_changed(&mut self);
    pub fn events(&mut self) -> Events;               // ejected, written since the last look, synchronised
}
```

```rust
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub max_transfer: usize,   // a multiple of the block and packet size; `buf` is at least this long
    pub read_only: bool,       // on top of the device's own flag
    pub vendor: [u8; 8],
    pub product: [u8; 16],
    pub revision: [u8; 4],
    pub serial: &'static str,  // ASCII, for VPD page 80
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Events { pub ejected: bool, pub written: bool, pub synchronised: bool }   // `events()` clears them
```

`next` does not lose its place if the driver could not start the transfer: it gives the same action again until
`sent` or `received`. `disk: None` is "no medium" (sense 02/3A). Bulk OUT transfers are asked for in multiples of
the packet size; `buf` is the driver's, 512 bytes to 64 KiB.

## USB driver (`platform/alioth/src/usb`)

`bmllm.msc=off|ram|readonly` decides whether the disk interface is there; the medium itself is attached later, by
the kernel, from the heap: `usb::disk_attach(Box<dyn BlockDevice + Send>)`, `usb::disk_detach(force) -> Option<Box<..>>`
(only between commands, unless forced), `usb::disk_events()`. No static memory for a disk. Endpoints: serial 1 IN, 2 OUT/IN;
network 3 OUT/IN, 4 IN; disk 5 OUT/IN (physical 10, 11).

## Who owns the USB disk

```text
Offline → LocalReadWrite ⇄ ExportPreparing → HostOwned → ImportValidating → LocalReadWrite
                                                              └→ RecoveryRequired → (a person) → LocalReadOnly
```

Only `file_share::Owner` changes the state, and it holds the block device: it is either in the filesystem, or with the
USB driver, or in the owner's hand. That makes two writers a type error, not a rule to remember.

## The kernel's side

`kernel/src/files.rs` has the one `Files` of a boot, shared as `Rc<RefCell<..>>` inside the interface's loop (one
core, no interrupt uses it). `file_share::both::Both` is what the web page and WebDAV see: the files in memory, with
the USB disk as the directory `USB disk`. The computer has the disk from the start; an eject brings it back.

| Boot argument | Meaning | Without it |
|---|---|---|
| `bmllm.files=on` | files over the network link; needs `bmllm.net=usb` to be reached | off |
| `bmllm.storage.size=32M` | bound of the files in memory; nothing is reserved | free memory less 512 MiB |
| `bmllm.msc=off\|ram\|readonly` | the phone is also a USB disk | off |
| `bmllm.msc.size=64M` | its size, reserved at start; at least 34M | 64M |
