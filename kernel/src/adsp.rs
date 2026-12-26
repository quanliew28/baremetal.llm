//! The audio DSP. `bmllm.adsp=N` (1 to 8) runs the first N steps of its start
//! and stops it again; without the word nothing here touches anything. The
//! firmware is the phone's own, from this image (`alioth-adsp-fw`) or `/adsp` on
//! the model disk.

use alloc::{format, vec, vec::Vec};

use platform_alioth::adsp::embedded;
use platform_alioth::adsp::lpass_dsp::dsp::{Image, MEMORY_BASE, MEMORY_SIZE, STEPS};
use platform_alioth::adsp::lpass_dsp::mdt;
pub(crate) use platform_alioth::adsp::{stop, Adsp};
use platform_alioth::ufs_dsu::{self, Store};
use storage_api::FileStore;

/// Reads a whole file of at most `most` bytes.
fn read(store: &mut Store<'_>, path: &str, most: u64) -> Result<Vec<u8>, &'static str> {
    let len = store.size(path).map_err(|_| "firmware file missing")?;
    if len > most {
        return Err("firmware file is too long");
    }
    let mut data = vec![0; len as usize];
    let mut at = 0;
    while at < data.len() {
        let n = store
            .read_at(path, at as u64, &mut data[at..])
            .map_err(|_| "firmware file cannot be read")?;
        if n == 0 {
            return Err("firmware file ends early");
        }
        at += n;
    }
    Ok(data)
}

type Files = (Vec<u8>, Vec<(usize, Vec<u8>)>);

fn files() -> Result<Files, &'static str> {
    if embedded("adsp.mdt").is_some() {
        return gather(|name, most| {
            let data = embedded(name).ok_or("firmware file missing")?;
            if data.len() as u64 > most {
                return Err("firmware file is too long");
            }
            Ok(data.to_vec())
        });
    }
    ufs_dsu::with_store(|store| gather(|name, most| read(store, &format!("/adsp/{name}"), most)))?
}

fn gather(
    mut read: impl FnMut(&str, u64) -> Result<Vec<u8>, &'static str>,
) -> Result<Files, &'static str> {
    let header = read("adsp.mdt", mdt::MAX_METADATA as u64)?;
    let plan = mdt::plan(&header, MEMORY_BASE as u32, MEMORY_SIZE)
        .map_err(|_| "the image's header is not understood or does not fit")?;
    let mut segments = Vec::new();
    for s in plan.segments.iter().filter(|s| s.file_size != 0) {
        let name = format!("adsp.b{:02}", s.index);
        segments.push((s.index, read(&name, s.file_size.into())?));
    }
    Ok((header, segments))
}

/// Steps 1 to `last`. With `last` 8 the DSP stays up and is returned, to be
/// given to [`stop`].
pub(crate) fn start(dtb: &'static [u8], last: u8) -> Result<Option<Adsp>, &'static str> {
    let (header, segments) = files()?;
    let segments: Vec<(usize, &[u8])> = segments.iter().map(|s| (s.0, &s.1[..])).collect();
    let image = Image {
        mdt: &header,
        segments: &segments,
    };
    platform_alioth::adsp::start(dtb, image, last).map_err(|s| s.why)
}

pub(crate) fn check(dtb: &'static [u8], bootargs: Option<&str>) {
    let Some(word) = bootargs.and_then(|b| {
        b.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.adsp="))
    }) else {
        return;
    };
    let Some(last) = word.parse().ok().filter(|n| (1..=STEPS).contains(n)) else {
        return println!("BMLLM: adsp: refused: the steps are 1 to {}", STEPS);
    };
    println!("BMLLM: adsp: steps 1 to {} start", last);
    match start(dtb, last) {
        Ok(Some(adsp)) => {
            if stop(adsp) {
                println!("BMLLM: adsp: OK up to step {}, stopped", last);
            } else {
                println!("BMLLM: adsp: FAIL the DSP is not shut down: restart the phone");
            }
        }
        Ok(None) => println!("BMLLM: adsp: OK up to step {}, stopped", last),
        Err(why) => println!("BMLLM: adsp: FAIL {}", why),
    }
}
