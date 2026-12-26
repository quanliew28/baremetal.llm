//! Reopen a disposable volume from bytes, including interrupted state saves.
mod common;
use app_host::{
    experience::{Entry, Experience},
    manager::Manager,
};
use block_device::{MemBlockDevice, PowerCut};
use common::*;
use fs_exfat::{builder, ExFatRw};

#[test]
fn state_and_experience_survive_remount_and_cut() {
    let mut image = vec![0; 1 << 20];
    builder::build(1 << 20, Some(0), &[], |at, bytes: &[u8]| {
        image[at as usize..at as usize + bytes.len()].copy_from_slice(bytes);
        Ok::<(), ()>(())
    })
    .unwrap();
    let id;
    {
        let mut fs = ExFatRw::mount(MemBlockDevice::new(&mut image, 512)).unwrap();
        let mut memory = Experience::new();
        memory.record(Entry {
            app: "counter".into(),
            task: "keep the tally".into(),
            worked: true,
            ..Entry::default()
        });
        memory.save(&mut fs).unwrap();
        let mut m = Manager::start(&mut fs, config()).unwrap();
        id = install(&mut m, &counter(1, ""));
        m.open(&id).unwrap();
        let mut clock = Clock::default();
        clock.settle(&mut m);
        for _ in 0..20 {
            clock.tap(&mut m, "Add");
        }
        m.save_all();
    }
    for cut in 0..256 {
        let mut copy = image.clone();
        let dev = PowerCut::new(MemBlockDevice::new(&mut copy, 512), cut, 1);
        let mut fs = ExFatRw::mount(dev).unwrap();
        {
            let mut m = Manager::start(&mut fs, config()).unwrap();
            m.open(&id).unwrap();
            let mut clock = Clock::default();
            clock.settle(&mut m);
            assert_eq!(count(&m, &id), 20);
            clock.tap(&mut m, "Add");
            m.save_all();
        }
        let interrupted = fs.into_device().cut();
        let (mut fs, _) = ExFatRw::recover(MemBlockDevice::new(&mut copy, 512)).unwrap();
        let (memory, warning) = Experience::load(&mut fs);
        assert_eq!(warning, None);
        assert_eq!(memory.entries()[0].task, "keep the tally");
        let mut m = Manager::start(&mut fs, config()).unwrap();
        m.open(&id).unwrap();
        Clock::default().settle(&mut m);
        let seen = count(&m, &id);
        assert!(matches!(seen, 20 | 21), "cut {cut}: {seen}");
        if !interrupted {
            assert_eq!(seen, 21);
            assert!(cut > 0);
            return;
        }
    }
    panic!("no completed write");
}
