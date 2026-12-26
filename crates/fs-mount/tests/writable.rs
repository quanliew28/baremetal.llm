//! `mount_writable` writes what `mount_auto` then reads, on both file systems.

use block_device::{BlockError, MemBlockDevice};
use fs_mount::{mount_auto, mount_writable, FsKind, MountError};
use storage_api::{FileStore, StorageError};

fn image(fs: mkdisk::Fs) -> Vec<u8> {
    let path = std::env::temp_dir().join(format!("bmllm-mount-{}-{fs:?}", std::process::id()));
    let files: &[(std::path::PathBuf, String)] = &[];
    match fs {
        mkdisk::Fs::Exfat => mkdisk::build_exfat_image(&path, Some(40), files).map(drop),
        mkdisk::Fs::Fat32 => mkdisk::build_image(&path, Some(40), files).map(drop),
    }
    .expect("image");
    let bytes = std::fs::read(&path).expect("read image");
    std::fs::remove_file(&path).ok();
    bytes
}

#[test]
fn what_is_written_is_there_after_a_new_mount() {
    for (fs, kind) in [
        (mkdisk::Fs::Fat32, FsKind::Fat32),
        (mkdisk::Fs::Exfat, FsKind::ExFat),
    ] {
        let mut bytes = image(fs);
        let mut store = mount_writable(MemBlockDevice::new(&mut bytes, 512)).expect("mount");
        assert_eq!(store.kind(), kind);
        store.create_dir_all("a/b").unwrap();
        store.write_atomic("a/b/c.bin", b"one").unwrap();
        store.write_atomic("a/b/c.bin", b"two").unwrap();
        drop(store);
        let mut store = mount_auto(MemBlockDevice::new(&mut bytes, 512)).expect("mount");
        assert_eq!(store.read_all("a/b/c.bin").unwrap(), b"two");
        if kind == FsKind::ExFat {
            // Still read-only unless asked.
            assert_eq!(store.write_atomic("x", b""), Err(StorageError::ReadOnly));
        }
        drop(store);
        let mut device = MemBlockDevice::new(&mut bytes, 512);
        device.set_read_only(true);
        assert_eq!(
            mount_writable(device).err(),
            Some(MountError::Device(BlockError::ReadOnly))
        );
    }
}
