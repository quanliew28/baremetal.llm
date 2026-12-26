//! What LFM3's parts take on the heap with sound, pictures and speech, beside
//! the two files themselves. HOST MEASUREMENT: the engine's own allocations,
//! counted; not the phone's memory map. Needs the model files.
//! `cargo test -p tui --release --test lfm3_memory -- --ignored --nocapture`

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use common::lfm3::{engine, Still};
use tui::engine::{Engine, EngineStep, Media, Picture};

static NOW: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: the system's allocator does the work; the count does not touch it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let now = NOW.fetch_add(layout.size(), Relaxed) + layout.size();
        PEAK.fetch_max(now, Relaxed);
        // SAFETY: the layout is the caller's.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        NOW.fetch_sub(layout.size(), Relaxed);
        // SAFETY: from `alloc` above, with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

/// Runs `work`; prints what stays and the most there was above the start.
fn measure(name: &str, work: impl FnOnce()) {
    let before = NOW.load(Relaxed);
    PEAK.store(before, Relaxed);
    work();
    let after = NOW.load(Relaxed);
    println!(
        "{name:44} peak +{:7.1} MiB, stays {:+7.1} MiB",
        mib(PEAK.load(Relaxed) - before),
        after as f64 / (1 << 20) as f64 - before as f64 / (1 << 20) as f64
    );
}

fn run(engine: &mut dyn Engine) {
    loop {
        match engine.step(0) {
            EngineStep::Done => return,
            EngineStep::Error(e) => panic!("{e:?}"),
            _ => {}
        }
    }
}

#[test]
#[ignore = "a measurement"]
fn what_the_parts_take() {
    let Some(mut engine) = engine(4, Still) else {
        return;
    };
    println!(
        "after loading, with both files: {:.1} MiB",
        mib(NOW.load(Relaxed))
    );
    let stats = engine.stats();
    println!(
        "chat of 2048 tokens: K/V {:.1} MiB, scratch {:.1} MiB, engine {:.1} MiB",
        mib(stats.kv_cache_bytes.unwrap_or(0) as usize),
        mib(stats.scratch_bytes.unwrap_or(0) as usize),
        mib(stats.engine_memory_bytes.unwrap_or(0) as usize)
    );
    let ask = |engine: &mut dyn Engine, media| {
        engine.reset();
        engine.start_with(media, "What is it?", 0).unwrap();
        run(engine);
    };
    measure("a question", || {
        engine.start("Say hello.", 0).unwrap();
        run(&mut engine);
    });
    for seconds in [4, 60] {
        measure(&format!("a sound of {seconds} s"), || {
            ask(&mut engine, Media::Sound(vec![0; 16_000 * seconds]));
        });
    }
    measure("a picture of 1024 x 1024", || {
        let picture = Picture {
            width: 1024,
            height: 1024,
            rgb: vec![128; 3 << 20],
        };
        ask(&mut engine, Media::Picture(picture));
    });
    engine.reset();
    let short = "The capital of France is Paris.";
    // Two hundred characters, the longest piece.
    let long = "it is composed mostly of rock and dust, with a surface covered in craters, mountains, \
                and valleys which can be seen from the earth on a clear night by anyone who cares to \
                look up at it for a while"
        .to_string();
    for (name, text) in [("a sentence said", short), ("200 characters said", &long)] {
        let mut kept = 0;
        measure(name, || {
            engine.speak(text).unwrap();
            run(&mut engine);
            kept = engine.spoken().unwrap().wav.len();
            engine.reset();
        });
        println!("    its sound: {:.2} MiB", mib(kept));
    }
    measure("a reply said while it is written", || {
        engine
            .start("Tell me about the Moon in three short sentences.", 0)
            .unwrap();
        engine.speak_along("").unwrap();
        run(&mut engine);
        if engine.speak_resume() {
            run(&mut engine);
        }
        engine.reset();
    });
}
