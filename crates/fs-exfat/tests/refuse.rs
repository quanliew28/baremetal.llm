//! What a writable mount refuses, and that a refusal writes nothing.

use block_device::{BlockDevice, MemBlockDevice};
use fs_exfat::{builder, ExFat, ExFatRw};
use storage_api::{FileStore, StorageError};

fn image(files: &[(&str, u64)]) -> (Vec<u8>, builder::BuiltImage) {
    let specs: Vec<builder::FileSpec> = files
        .iter()
        .map(|&(path, size)| builder::FileSpec {
            path,
            size,
            fragmented: false,
        })
        .collect();
    let mut image = vec![0u8; 1 << 20];
    let built = builder::build(1 << 20, Some(0), &specs, |at, bytes: &[u8]| {
        image[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        Ok::<(), ()>(())
    })
    .unwrap();
    (image, built)
}

fn refused(image: &mut [u8]) -> StorageError {
    let before = image.to_vec();
    let error = ExFatRw::mount(MemBlockDevice::new(image, 512)).expect_err("mounted");
    assert_eq!(image, before, "a refusal wrote");
    error
}

#[test]
fn read_only_dirty_and_inconsistent_volumes_are_refused() {
    let (good, built) = image(&[("a.bin", 2000), ("b.bin", 2000)]);
    let bitmap = built.data_offset as usize
        + (built.bitmap_first_cluster as usize - 2) * built.cluster_bytes as usize;
    let a = &built.files[0];
    let bit = (a.first_cluster - 2) as usize;

    let mut copy = good.clone();
    let mut device = MemBlockDevice::new(&mut copy, 512);
    device.set_read_only(true);
    assert_eq!(ExFatRw::mount(device).err(), Some(StorageError::ReadOnly));

    let mut dirty = good.clone();
    dirty[106] |= 2;
    assert!(matches!(refused(&mut dirty), StorageError::Corrupt(_)));
    // It still reads.
    assert!(ExFat::mount(MemBlockDevice::new(&mut dirty, 512)).is_ok());

    let mut failing = good.clone();
    failing[106] |= 4;
    assert!(matches!(refused(&mut failing), StorageError::Corrupt(_)));

    // A file's cluster marked free: allocating it would overwrite the file.
    let mut unmarked = good.clone();
    unmarked[bitmap + bit / 8] &= !(1 << (bit % 8));
    assert!(matches!(refused(&mut unmarked), StorageError::Corrupt(_)));
    // And no repair for that.
    unmarked[106] |= 2;
    let before = unmarked.clone();
    assert!(ExFatRw::recover(MemBlockDevice::new(&mut unmarked, 512)).is_err());
    assert_eq!(unmarked, before);

    // Lost clusters only cost space.
    let mut leaked = good.clone();
    leaked[bitmap + 100] = 0xFF;
    let mut fs = ExFatRw::mount(MemBlockDevice::new(&mut leaked, 512)).unwrap();
    assert_eq!(fs.check().unwrap().leaked_clusters, 8);
    drop(fs);
    let (mut fs, report) = ExFatRw::recover(MemBlockDevice::new(&mut leaked, 512)).unwrap();
    assert_eq!(report.leaked_clusters, 8);
    assert_eq!(fs.check().unwrap().leaked_clusters, 0);
}

#[test]
fn what_cannot_be_done_changes_nothing() {
    let (mut mem, _) = image(&[("dir/a.bin", 100)]);
    let mut fs = ExFatRw::mount(MemBlockDevice::new(&mut mem, 512)).unwrap();
    let free = fs.info().free_bytes.unwrap();
    let before = fs.into_device().bytes().to_vec();
    let mut mem2 = before.clone();
    let mut fs = ExFatRw::mount(MemBlockDevice::new(&mut mem2, 512)).unwrap();

    let too_big = vec![1u8; free as usize + 1];
    assert_eq!(
        fs.write_atomic("big", &too_big),
        Err(StorageError::QuotaExceeded)
    );
    assert_eq!(
        fs.truncate("dir/a.bin", u64::MAX),
        Err(StorageError::QuotaExceeded)
    );
    assert_eq!(
        fs.write_at("dir/a.bin", u64::MAX, b"x"),
        Err(StorageError::QuotaExceeded)
    );
    assert_eq!(fs.remove_dir("dir"), Err(StorageError::BadPath));
    assert_eq!(fs.remove("dir"), Err(StorageError::NotFound));
    assert_eq!(fs.create_dir("dir"), Err(StorageError::BadPath));
    assert_eq!(fs.create("DIR/A.BIN"), Err(StorageError::BadPath));
    assert_eq!(fs.rename("dir", "dir/inside"), Err(StorageError::BadPath));
    assert_eq!(fs.rename("nothing", "x"), Err(StorageError::NotFound));
    for bad in ["", "..", "a/../b", "a:b", "trailing.", "a\\b"] {
        assert_eq!(fs.create(bad), Err(StorageError::BadPath), "{bad:?}");
    }
    assert_eq!(fs.create(&"n".repeat(211)), Err(StorageError::BadPath));
    assert_eq!(fs.into_device().bytes(), before, "a refusal wrote");
}

#[test]
fn a_source_that_fails_leaves_the_old_file_and_a_clean_volume() {
    let (mut mem, _) = image(&[]);
    let mut fs = ExFatRw::mount(MemBlockDevice::new(&mut mem, 512)).unwrap();
    fs.write_atomic("f", b"old").unwrap();
    let free = fs.info().free_bytes;
    let mut pieces = 0;
    let result = fs.write_from("f", 200_000, |out| {
        out.fill(9);
        pieces += 1;
        if pieces == 3 {
            Err(StorageError::Device("source gone"))
        } else {
            Ok(())
        }
    });
    assert_eq!(result, Err(StorageError::Device("source gone")));
    assert_eq!(fs.info().free_bytes, free);
    assert_eq!(fs.read_all("f").unwrap(), b"old");
    assert_eq!(fs.check().unwrap().leaked_clusters, 0);
    let mut fs = ExFatRw::mount(fs.into_device()).expect("still clean");
    fs.write_atomic("f", b"new").unwrap();
}

#[test]
fn the_read_only_mount_never_writes() {
    let (mut mem, _) = image(&[("a", 10)]);
    let before = mem.clone();
    let mut device = MemBlockDevice::new(&mut mem, 512);
    assert!(!device.info().read_only);
    device.set_read_only(false);
    let mut fs = ExFat::mount(device).unwrap();
    assert!(fs.info().read_only);
    assert_eq!(fs.write_atomic("a", b"x"), Err(StorageError::ReadOnly));
    assert_eq!(fs.remove("a"), Err(StorageError::ReadOnly));
    assert_eq!(fs.create_dir_all("d"), Err(StorageError::ReadOnly));
    assert_eq!(fs.into_device().bytes(), before);
}
