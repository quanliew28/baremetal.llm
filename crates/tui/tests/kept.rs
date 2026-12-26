//! The apps' files over a medium that is there, gone or full.
#![cfg(feature = "apps")]

use std::cell::RefCell;
use std::rc::Rc;

use persist::testing::{CrashOutcome, MemStore};
use storage_api::{FileStore, StorageError};
use tui::apps::desk::Desk;
use tui::apps::kept::{Kept, MOST_BYTES};
use tui::storage::StoreHost;

#[derive(Clone, Default)]
struct Disk(Rc<RefCell<MemStore>>, Rc<RefCell<usize>>);

impl StoreHost for Disk {
    fn with_store(&mut self, f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
        *self.1.borrow_mut() += 1;
        f(&mut *self.0.borrow_mut());
        true
    }
}

struct NoDisk;
impl StoreHost for NoDisk {
    fn with_store(&mut self, _: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
        false
    }
}

fn kept(disk: &Disk) -> Kept {
    Kept::new(Some(Box::new(disk.clone())))
}

#[test]
fn what_is_written_is_there_after_a_restart_and_reads_need_no_medium() {
    let disk = Disk::default();
    let mut files = kept(&disk);
    files.create_dir_all("apps/notes").unwrap();
    files.write_atomic("apps/notes/a", b"one").unwrap();
    files.write_atomic("apps/notes/b", b"two").unwrap();
    files.remove("apps/notes/b").unwrap();
    assert!(files.lasts());
    let mut files = kept(&disk);
    assert_eq!(files.read_all("apps/notes/a").unwrap(), b"one");
    let mounts = *disk.1.borrow();
    assert_eq!(files.size("apps/notes/a"), Ok(3));
    assert_eq!(files.size("apps/notes/b"), Err(StorageError::NotFound));
    assert_eq!(files.list("apps").unwrap()[0].name, "notes");
    assert_eq!(*disk.1.borrow(), mounts);
}

#[test]
fn without_storage_it_lasts_until_the_restart() {
    for host in [None, Some(Box::new(NoDisk) as Box<dyn StoreHost>)] {
        let mut files = Kept::new(host);
        assert!(!files.lasts());
        files.create_dir_all("desk").unwrap();
        files.write_atomic("desk/a", b"x").unwrap();
        assert_eq!(files.read_all("desk/a").unwrap(), b"x");
    }
}

#[test]
fn a_medium_that_refuses_changes_nothing() {
    let disk = Disk::default();
    let mut files = kept(&disk);
    files.create_dir_all("apps").unwrap();
    files.write_atomic("apps/a", b"old").unwrap();
    disk.0.borrow_mut().crash_at(1, CrashOutcome::Old);
    assert!(files.write_atomic("apps/a", b"new").is_err());
    assert_eq!(files.read_all("apps/a").unwrap(), b"old");
    assert!(files.remove("apps/a").is_err());
    assert_eq!(files.size("apps/a"), Ok(3));
}

#[test]
fn it_stays_in_its_directories_and_under_its_limit() {
    let mut files = Kept::new(None);
    for path in ["chat/1", "settings", "../apps/x", "models/a"] {
        assert_eq!(files.create_dir_all(path), Err(StorageError::BadPath));
        assert_eq!(files.write_atomic(path, b""), Err(StorageError::BadPath));
    }
    files.create_dir_all("apps").unwrap();
    let much = vec![0; MOST_BYTES];
    files.write_atomic("apps/a", &much).unwrap();
    files.write_atomic("apps/a", &much).unwrap();
    assert_eq!(
        files.write_atomic("apps/b", b"x"),
        Err(StorageError::QuotaExceeded)
    );
}

#[test]
fn the_launcher_finds_its_apps_again() {
    let disk = Disk::default();
    let mut files = kept(&disk);
    let mut desk = Desk::new(&mut files);
    let id = desk.manager().unwrap().list()[0].id.clone();
    desk.manager().unwrap().remove(&id).unwrap();
    let left = desk.manager().unwrap().list().len();
    drop(desk);
    let mut files = kept(&disk);
    let mut desk = Desk::new(&mut files);
    assert_eq!(desk.manager().unwrap().list().len(), left);
}
