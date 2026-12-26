//! The image code against the phone's own firmware files, which are not in the
//! repository. Ignored unless asked for:
//! `BMLLM_PHONE_FILES=<folder> cargo test --test phone -- --ignored`

use std::path::PathBuf;

use lpass_dsp::dsp::{MEMORY_BASE, MEMORY_SIZE};
use lpass_dsp::mdt;

#[test]
#[ignore = "needs the phone's firmware files"]
fn the_phones_image_is_placed_inside_its_memory() {
    let folder = PathBuf::from(std::env::var_os("BMLLM_PHONE_FILES").expect("BMLLM_PHONE_FILES"))
        .join("adsp");
    let header = std::fs::read(folder.join("adsp.mdt")).expect("adsp.mdt");
    let plan = mdt::plan(&header, MEMORY_BASE as u32, MEMORY_SIZE).expect("the header");
    assert!(plan.size <= MEMORY_SIZE);
    assert!(!plan.segments.is_empty());
    let mut ends = Vec::new();
    for s in &plan.segments {
        let file = folder.join(format!("adsp.b{:02}", s.index));
        if s.file_size != 0 {
            let len = std::fs::metadata(&file).expect("a segment file").len();
            assert_eq!(len, u64::from(s.file_size), "segment {}", s.index);
        }
        assert!(s.file_size <= s.memory_size);
        ends.push((s.offset, s.offset + s.memory_size));
    }
    ends.sort_unstable();
    assert!(ends.windows(2).all(|w| w[0].1 <= w[1].0), "overlap");
    assert!(ends.last().is_some_and(|e| e.1 <= plan.size));
}
