//! `bmllm-worker MODEL.gguf [CONTEXT] [THREADS]`: this computer or phone as one
//! of several devices (`tools/devices/README.md`), over its standard input and
//! output.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use backend_aarch64::Aarch64;
use device_worker::{serve, Device, Loaded};
use inference_core::{KvType, Model, SessionOptions};
use model_format::{Gguf, Limits};
use platform_hosted::{detect_cpu_features, ThreadPool};
use tokenizer::Tokenizer;

struct Host {
    input: Receiver<Vec<u8>>,
    bytes: Vec<u8>,
    at: usize,
    closed: bool,
    start: Instant,
    zones: Vec<PathBuf>,
    asked: Instant,
    last: Instant,
}

/// A phone's processor sensors, as far as it shows them.
fn zones() -> Vec<PathBuf> {
    let Ok(folder) = std::fs::read_dir("/sys/class/thermal") else {
        return Vec::new();
    };
    folder
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            std::fs::read_to_string(p.join("type")).is_ok_and(|t| t.starts_with("cpu"))
                && temperature(p).is_some()
        })
        .map(|p| p.join("temp"))
        .collect()
}

fn temperature(zone: &Path) -> Option<i32> {
    let file = if zone.is_dir() {
        &zone.join("temp")
    } else {
        zone
    };
    let value = std::fs::read_to_string(file).ok()?.trim().parse().ok()?;
    (1000..150_000).contains(&value).then_some(value)
}

/// How long all threads stay awake after a step.
const AWAKE: Duration = Duration::from_millis(40);

/// Work stops at this many thousandths of a degree, as in the kernel.
const TOO_HOT: i32 = 85_000;

impl Host {
    fn hottest(&self) -> Option<i32> {
        self.zones.iter().filter_map(|z| temperature(z)).max()
    }
}

impl Device for Host {
    fn read(&mut self, out: &mut [u8]) -> usize {
        if self.at == self.bytes.len() {
            match self.input.try_recv() {
                Ok(bytes) => (self.bytes, self.at) = (bytes, 0),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.closed = true,
            }
        }
        let n = out.len().min(self.bytes.len() - self.at);
        out[..n].copy_from_slice(&self.bytes[self.at..self.at + n]);
        self.at += n;
        n
    }
    fn is_closed(&self) -> bool {
        self.closed
    }
    fn rest(&mut self) {
        // A processor that sleeps between two steps of a split model gets a low
        // clock, and each step would take several times as long.
        if self.last.elapsed() < AWAKE {
            std::hint::spin_loop();
            return;
        }
        match self.input.recv() {
            Ok(bytes) => (self.bytes, self.at) = (bytes, 0),
            Err(_) => self.closed = true,
        }
    }
    fn write(&mut self, bytes: &[u8]) {
        self.last = Instant::now();
        let mut out = io::stdout().lock();
        if out.write_all(bytes).and_then(|()| out.flush()).is_err() {
            self.closed = true;
        }
    }
    fn now_us(&self) -> u64 {
        self.start.elapsed().as_micros() as u64
    }
    fn facts(&self, out: &mut String) {
        out.push_str(" system=");
        out.push_str(std::env::consts::OS);
        if let Some(t) = self.hottest() {
            out.push_str(&format!(" temp_mc={t}"));
        }
    }
    fn may_work(&mut self) -> bool {
        if self.asked.elapsed().as_millis() < 250 {
            return true;
        }
        self.asked = Instant::now();
        self.hottest().is_none_or(|t| t < TOO_HOT)
    }
}

fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let number = |i: usize, or: usize| args.get(i).map_or(Ok(or), |v| v.parse::<usize>());
    let bad = |_| "usage: bmllm-worker MODEL.gguf [CONTEXT] [THREADS]".to_string();
    let path = args.first().ok_or(()).map_err(bad)?;
    let context = number(1, 1024).map_err(|_| bad(()))?;
    let threads = number(2, 4).map_err(|_| bad(()))?.clamp(1, 16);
    let mut bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    let limits = Limits::default();
    let features = detect_cpu_features();
    let error = |e: &dyn std::fmt::Debug| format!("{path}: {e:?}");
    // As the app and the kernel do: rows interleaved in place, same results.
    let proofs = if features.dotprod {
        let mut parts = [&mut bytes[..]];
        let go = &mut || true;
        Some((
            inference_core::repack_q4_0x4(&mut parts, &limits, go).map_err(|e| error(&e))?,
            inference_core::repack_q8_0x4(&mut parts, &limits, go).map_err(|e| error(&e))?,
            inference_core::repack_kx4(&mut parts, &limits, go).map_err(|e| error(&e))?,
        ))
    } else {
        None
    };
    let gguf = Gguf::parse(&bytes, &limits).map_err(|e| error(&e))?;
    let mut model = Model::load(&gguf).map_err(|e| error(&e))?;
    if let Some((q4, q8, k)) = &proofs {
        model.adopt_q4_0x4(q4).map_err(|e| error(&e))?;
        model.adopt_q8_0x4(q8).map_err(|e| error(&e))?;
        model.adopt_kx4(k).map_err(|e| error(&e))?;
    }
    let tokenizer = Tokenizer::from_gguf(&gguf).map_err(|e| error(&e))?;
    let (send, input) = channel();
    std::thread::spawn(move || {
        let mut buffer = vec![0; 1 << 16];
        while let Ok(n @ 1..) = io::stdin().lock().read(&mut buffer) {
            if send.send(buffer[..n].to_vec()).is_err() {
                break;
            }
        }
    });
    let mut host = Host {
        input,
        bytes: Vec::new(),
        at: 0,
        closed: false,
        start: Instant::now(),
        zones: zones(),
        asked: Instant::now(),
        last: Instant::now(),
    };
    let options = SessionOptions {
        kv_type: KvType::F32,
        context_len: context.clamp(64, model.config.max_seq_len.max(64)),
        max_bytes: u64::MAX,
    };
    let backend = Aarch64::new(features);
    if let Some(cores) = platform_hosted::affinity::pin_auto(Some(threads)) {
        eprintln!("runs on cores {cores:?}");
    }
    let pool = ThreadPool::new(threads);
    pool.set_worker_spin(AWAKE);
    let loaded = Loaded::new(&gguf, &model, &tokenizer);
    serve(&mut host, &loaded, options, 16, &backend, &pool).map_err(|e| error(&e))
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
