//! Every change, cut at every write it makes (and with the writes of the last
//! unflushed stretch reordered), must leave a volume that reads as before or
//! after the change, and that an explicit repair makes writable again.

use block_device::{check_request, BlockDevice, BlockError, BlockInfo, PowerCut};
use fs_exfat::{builder, CheckReport, ExFat, ExFatRw};
use std::collections::BTreeMap;
use storage_api::{FileStore, StorageError};

const BS: usize = 512;

#[derive(Clone)]
enum Op {
    Write(u64, Vec<u8>),
    Flush,
}

/// A device that keeps its image and the order of what was done to it.
struct Recorder {
    image: Vec<u8>,
    log: Vec<Op>,
}

impl BlockDevice for Recorder {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BS as u32,
            block_count: (self.image.len() / BS) as u64,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        let at = lba as usize * BS;
        buf.copy_from_slice(&self.image[at..at + buf.len()]);
        Ok(())
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        let at = lba as usize * BS;
        self.image[at..at + buf.len()].copy_from_slice(buf);
        self.log.push(Op::Write(lba, buf.to_vec()));
        Ok(())
    }
    fn flush(&mut self) -> Result<(), BlockError> {
        self.log.push(Op::Flush);
        Ok(())
    }
}

fn recorder(image: Vec<u8>) -> Recorder {
    Recorder {
        image,
        log: Vec::new(),
    }
}

/// `None` is a directory.
type Tree = BTreeMap<String, Option<Vec<u8>>>;

fn tree(image: &[u8]) -> Tree {
    let mut fs = ExFat::mount(recorder(image.to_vec())).expect("read-only mount");
    let mut out = Tree::new();
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        for e in fs
            .list(&dir)
            .unwrap_or_else(|e| panic!("list {dir:?}: {e}"))
        {
            let path = if dir.is_empty() {
                e.name.clone()
            } else {
                format!("{dir}/{}", e.name)
            };
            let value = if e.is_dir {
                dirs.push(path.clone());
                None
            } else {
                Some(
                    fs.read_all(&path)
                        .unwrap_or_else(|e| panic!("read {path}: {e}")),
                )
            };
            // Two sets of one name: what a lookup finds is the first.
            out.entry(path).or_insert(value);
        }
    }
    out
}

fn data(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add((i >> 9) as u8) ^ seed)
        .collect()
}

/// A 2 MiB volume with 512-byte clusters. The builder packs entry sets with no
/// regard to sectors, as other systems do, so some of these cross one.
fn base() -> Vec<u8> {
    let long = "a-name-long-enough-to-need-several-entries-for-itself-0123456789";
    let names: Vec<String> = (0..6).map(|i| format!("seed/{i}-{long}")).collect();
    let mut specs: Vec<builder::FileSpec> = names
        .iter()
        .map(|p| builder::FileSpec {
            path: p,
            size: 700,
            fragmented: false,
        })
        .collect();
    specs.push(builder::FileSpec {
        path: "keep.bin",
        size: 1500,
        fragmented: true,
    });
    let mut image = vec![0u8; 2 << 20];
    let built = builder::build(image.len() as u64, Some(0), &specs, |at, bytes: &[u8]| {
        image[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        Ok::<(), ()>(())
    })
    .unwrap();
    for (n, file) in built.files.iter().enumerate() {
        let bytes = data(file.size as usize, n as u8);
        for (i, chunk) in bytes.chunks(built.cluster_bytes as usize).enumerate() {
            let at =
                file.offset as usize + i * (file.cluster_stride * built.cluster_bytes) as usize;
            image[at..at + chunk.len()].copy_from_slice(chunk);
        }
    }
    image
}

type Rw = ExFatRw<Recorder>;

fn apply(image: &[u8], f: impl FnOnce(&mut Rw)) -> (Vec<u8>, Vec<Op>) {
    let mut fs = ExFatRw::mount(recorder(image.to_vec())).expect("writable mount");
    f(&mut fs);
    let report = fs.check().expect("check after the change");
    assert_eq!(report.leaked_clusters, 0, "a change leaked clusters");
    assert_eq!(report.leftovers, 0);
    let dev = fs.into_device();
    (dev.image, dev.log)
}

fn put(image: &mut [u8], lba: u64, bytes: &[u8]) {
    let at = lba as usize * BS;
    image[at..at + bytes.len()].copy_from_slice(bytes);
}

/// Every image a power cut during `log` can leave: each write cut off (torn in
/// the middle if it is long), and each with one unflushed write lost before it.
fn crash_states(base: &[u8], log: &[Op]) -> Vec<Vec<u8>> {
    let mut states = Vec::new();
    let mut durable = base.to_vec();
    let mut pending: Vec<(u64, &[u8])> = Vec::new();
    for op in log {
        match op {
            Op::Flush => {
                for (lba, bytes) in pending.drain(..) {
                    put(&mut durable, lba, bytes);
                }
            }
            Op::Write(lba, bytes) => {
                pending.push((*lba, bytes));
                // All of the stretch so far, all but one of it, and only the last.
                let build = |keep: &dyn Fn(usize) -> bool| {
                    let mut image = durable.clone();
                    for (i, (lba, bytes)) in pending.iter().enumerate() {
                        if keep(i) {
                            put(&mut image, *lba, bytes);
                        }
                    }
                    image
                };
                let last = pending.len() - 1;
                states.push(build(&|_| true));
                states.push(build(&|i| i == last));
                for lost in 0..last.min(8) {
                    states.push(build(&|i| i != lost));
                }
                if bytes.len() > BS {
                    let mut image = build(&|i| i != last);
                    put(&mut image, *lba, &bytes[..bytes.len() / 2 / BS * BS]);
                    states.push(image);
                }
            }
        }
    }
    states
}

/// Runs `f` on `image`, then checks every crash state. `both` allows a state
/// that holds the union of before and after (a rename that is not atomic).
fn check_cuts(name: &str, image: &[u8], both: bool, f: impl FnOnce(&mut Rw)) -> Vec<u8> {
    let before = tree(image);
    let (done, log) = apply(image, f);
    let after = tree(&done);
    assert_ne!(before, after, "{name}: nothing changed");
    let mut union = before.clone();
    union.extend(after.clone());
    let states = crash_states(image, &log);
    assert!(!states.is_empty());
    for (n, state) in states.iter().enumerate() {
        let seen = tree(state);
        assert!(
            seen == before || seen == after || (both && seen == union),
            "{name}: state {n}/{} is neither before nor after: {:?}",
            states.len(),
            seen.keys().collect::<Vec<_>>()
        );
        // Unless the cut left it clean, writing is refused until repaired.
        let clean = ExFatRw::mount(recorder(state.clone()));
        if state[106] & 2 != 0 {
            assert!(
                matches!(clean, Err(StorageError::Corrupt(_))),
                "{name}: state {n} dirty but mounted"
            );
        }
        let (mut fs, _) = ExFatRw::recover(recorder(state.clone()))
            .unwrap_or_else(|e| panic!("{name}: state {n}: recover: {e}"));
        let report: CheckReport = fs.check().unwrap();
        assert_eq!(
            (report.leaked_clusters, report.leftovers),
            (0, 0),
            "{name}: state {n}"
        );
        fs.write_atomic("after.bin", b"still writable")
            .unwrap_or_else(|e| panic!("{name}: state {n}: write after repair: {e}"));
        let repaired = fs.into_device().image;
        let mut got = tree(&repaired);
        assert_eq!(
            got.remove("after.bin"),
            Some(Some(b"still writable".to_vec()))
        );
        assert!(
            got == before || got == after || (both && got == union),
            "{name}: state {n}: repair changed what was there"
        );
    }
    println!("{name}: {} crash states", states.len());
    done
}

#[test]
fn every_change_survives_a_cut_at_every_write() {
    let mut image = base();
    let long = "a-name-long-enough-to-need-several-entries-for-itself-0123456789";

    image = check_cuts("mkdir", &image, false, |fs| fs.create_dir("dir").unwrap());
    image = check_cuts("create", &image, false, |fs| {
        fs.write_atomic("dir/new.bin", &data(5000, 1)).unwrap()
    });
    image = check_cuts("replace", &image, false, |fs| {
        fs.write_atomic("dir/new.bin", &data(3000, 2)).unwrap()
    });
    image = check_cuts("empty file", &image, false, |fs| {
        fs.create("dir/e").unwrap()
    });
    // Takes the cluster after new.bin, so that appending has to chain it.
    image = check_cuts("neighbour", &image, false, |fs| {
        fs.write_atomic("wall.bin", &data(600, 3)).unwrap()
    });
    image = check_cuts("append, to a chain", &image, false, |fs| {
        fs.write_at("dir/new.bin", 3000, &data(4000, 4)).unwrap()
    });
    image = check_cuts("append to a chain", &image, false, |fs| {
        fs.write_at("dir/new.bin", 7000, &data(70_000, 5)).unwrap()
    });
    image = check_cuts("write past a gap", &image, false, |fs| {
        fs.write_at("dir/e", 2000, b"tail").unwrap()
    });
    image = check_cuts("truncate shorter", &image, false, |fs| {
        fs.truncate("dir/new.bin", 900).unwrap()
    });
    image = check_cuts("truncate longer", &image, false, |fs| {
        fs.truncate("dir/new.bin", 9000).unwrap()
    });
    image = check_cuts("remove chained", &image, false, |fs| {
        fs.remove("keep.bin").unwrap()
    });
    image = check_cuts("rename in place", &image, false, |fs| {
        fs.rename("wall.bin", "WALL.bin").unwrap()
    });
    image = check_cuts("rename across", &image, true, |fs| {
        fs.rename("WALL.bin", "dir/wall.bin").unwrap()
    });
    image = check_cuts("rename longer", &image, true, |fs| {
        fs.rename("dir/wall.bin", "dir/a-much-longer-name-than-before.bin")
            .unwrap()
    });
    // Sets as another system lays them, some across two sectors.
    for i in 0..3 {
        image = check_cuts("replace a foreign set", &image, false, |fs| {
            fs.write_atomic(&format!("seed/{i}-{long}"), &data(100, 40 + i))
                .unwrap()
        });
    }
    for i in 3..6 {
        image = check_cuts("remove a foreign set", &image, false, |fs| {
            fs.remove(&format!("seed/{i}-{long}")).unwrap()
        });
    }
    // Enough files to make the root and a sub-directory grow.
    image = check_cuts("mkdir in mkdir", &image, false, |fs| {
        fs.create_dir("dir/sub").unwrap()
    });
    for i in 0..12 {
        image = check_cuts("directory growth", &image, false, |fs| {
            fs.create(&format!("dir/sub/{i:02}.bin")).unwrap()
        });
        image = check_cuts("root growth", &image, false, |fs| {
            fs.create_dir(&format!("top{i:02}")).unwrap()
        });
    }
    image = check_cuts("remove an empty directory", &image, false, |fs| {
        fs.remove_dir("top00").unwrap()
    });
    check_cuts("rename a directory", &image, true, |fs| {
        fs.rename("dir/sub", "moved").unwrap()
    });
}

#[test]
fn a_cut_overwrite_changes_only_the_bytes_written() {
    let (image, _) = apply(&base(), |fs| {
        fs.write_atomic("over.bin", &data(4000, 7)).unwrap()
    });
    let old = data(4000, 7);
    let new = data(2000, 8);
    for cut in 0.. {
        let mut fs = ExFatRw::mount(PowerCut::new(recorder(image.clone()), cut, 1)).expect("mount");
        let result = fs.write_at("over.bin", 1000, &new);
        let device = fs.into_device();
        let cut_happened = device.cut();
        let after = device.into_inner().image;
        let got = tree(&after).remove("over.bin").flatten().unwrap();
        assert_eq!(got.len(), old.len());
        for (i, &b) in got.iter().enumerate() {
            let in_range = (1000..3000).contains(&i);
            assert!(b == old[i] || (in_range && b == new[i - 1000]), "byte {i}");
        }
        if !cut_happened {
            result.unwrap();
            break;
        }
        assert!(result.is_err());
    }
}
