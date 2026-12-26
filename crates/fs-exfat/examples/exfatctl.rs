//! Drives [`fs_exfat::ExFatRw`] on an exFAT image FILE, for checks against
//! another system's implementation (`tools/exfat-macos-check.sh`). It refuses
//! anything but a regular file.

use block_device::{check_request, BlockDevice, BlockError, BlockInfo};
use fs_exfat::{ExFat, ExFatRw};
use std::fs::{File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::process::exit;
use storage_api::{FileStore, StorageError};

const BS: usize = 512;

struct Image {
    file: File,
    blocks: u64,
}

impl BlockDevice for Image {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BS as u32,
            block_count: self.blocks,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        self.file
            .read_exact_at(buf, lba * BS as u64)
            .map_err(|_| BlockError::Io)
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        // Zeros over zeros are not written, so a sparse image stays sparse.
        if buf.iter().all(|&b| b == 0) {
            let mut old = vec![0; buf.len()];
            self.read_blocks(lba, &mut old)?;
            if old == buf {
                return Ok(());
            }
        }
        self.file
            .write_all_at(buf, lba * BS as u64)
            .map_err(|_| BlockError::Io)
    }
    fn flush(&mut self) -> Result<(), BlockError> {
        // One process, one file: the page cache is the medium here.
        Ok(())
    }
}

fn open(path: &str) -> Image {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .expect("open image");
    let meta = file.metadata().expect("stat image");
    assert!(meta.is_file(), "{path} is not a regular file");
    Image {
        file,
        blocks: meta.len() / BS as u64,
    }
}

fn walk(fs: &mut ExFat<Image>) -> Result<(), StorageError> {
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        // Only ASCII paths can be asked for through `FileStore`.
        let Ok(list) = fs.list(&dir) else { continue };
        for e in list {
            let path = format!("{dir}{}{}", if dir.is_empty() { "" } else { "/" }, e.name);
            println!("{}\t{}\t{path}", if e.is_dir { "d" } else { "f" }, e.size);
            if e.is_dir {
                dirs.push(path);
            }
        }
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), StorageError> {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    let number = |s: &str| s.parse::<u64>().expect("number");
    let local = |p: &str| std::fs::read(p).expect("read local file");
    let [image, command, rest @ ..] = a.as_slice() else {
        eprintln!("usage: exfatctl <image> ls|check|repair|put|write-at|truncate|mv|rm|mkdir|rmdir|big ...");
        exit(2);
    };
    if *command == "ls" {
        return walk(&mut ExFat::mount(open(image))?);
    }
    if *command == "repair" {
        println!("{:?}", ExFatRw::recover(open(image))?.1);
        return Ok(());
    }
    let mut fs = ExFatRw::mount(open(image))?;
    match (*command, rest) {
        ("check", []) => println!("{:?}", fs.check()?),
        ("put", [from, path]) => {
            let bytes = local(from);
            let mut at = 0;
            fs.write_from(path, bytes.len() as u64, |out| {
                out.copy_from_slice(&bytes[at..at + out.len()]);
                at += out.len();
                Ok(())
            })?;
        }
        ("write-at", [path, offset, from]) => fs.write_at(path, number(offset), &local(from))?,
        ("truncate", [path, len]) => fs.truncate(path, number(len))?,
        ("mv", [from, to]) => fs.rename(from, to)?,
        ("rm", [path]) => fs.remove_file(path)?,
        ("mkdir", [path]) => fs.create_dir(path)?,
        ("rmdir", [path]) => fs.remove_dir(path)?,
        // A file of zeros with a mark at its start, at 4 GiB and at its end.
        ("big", [path, len]) => {
            let len = number(len);
            let mut at = 0u64;
            fs.write_from(path, len, |out| {
                out.fill(0);
                for mark in [0, 1 << 32, len - 8] {
                    for i in 0..8u64 {
                        if (at..at + out.len() as u64).contains(&(mark + i)) {
                            out[(mark + i - at) as usize] = b'A' + i as u8;
                        }
                    }
                }
                at += out.len() as u64;
                Ok(())
            })?;
        }
        _ => {
            eprintln!("unknown command");
            exit(2);
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(e) = run(&args) {
        eprintln!("exfatctl: {e}");
        exit(1);
    }
}
