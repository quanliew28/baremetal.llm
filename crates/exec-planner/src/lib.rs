//! A small execution planner: how many workers read a prompt and write the
//! reply, the prefill chunk, and which kernels.
//!
//! A [`Plan`] comes from, in this order of precedence: what was asked for by
//! hand ([`Plan::overridden`]), a stored profile that matches this [`Identity`]
//! exactly ([`decode`]), or the caller's safe default. [`tune`] measures a few
//! candidates within a time budget to make such a profile. Nothing here
//! changes a result, only where and in what pieces it is computed.
//!
//! `no_std`, no allocation, no `unsafe`; the caller does the file and clock
//! work, so a native build can use it too.
#![no_std]
#![forbid(unsafe_code)]

use core::fmt::Write;

/// The prefill chunks tried and accepted.
pub const BATCHES: [u16; 4] = [16, 32, 64, 128];
/// Most workers a stored profile may name.
pub const MAX_WORKERS: u16 = 256;
/// A profile is never longer than this.
pub const MAX_PROFILE_BYTES: usize = 2048;
/// A candidate must be this much faster to replace the one held, percent:
/// a few short runs cannot tell smaller differences from noise.
pub const MARGIN_PERCENT: u64 = 3;

const HEADER: &str = "bmllm-tune 1";

/// What a measurement depends on. A stored profile is used only if every
/// field is the same, byte for byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity<'a> {
    pub device: &'a str,
    /// Cores, clocks and instruction sets.
    pub cpu: &'a str,
    pub model: &'a str,
    pub quantization: &'a str,
    /// The kernels' version.
    pub kernels: &'a str,
    /// The program's version.
    pub runtime: &'a str,
}

impl<'a> Identity<'a> {
    fn fields(&self) -> [(&'static str, &'a str); 6] {
        [
            ("device", self.device),
            ("cpu", self.cpu),
            ("model", self.model),
            ("quantization", self.quantization),
            ("kernels", self.kernels),
            ("runtime", self.runtime),
        ]
    }
}

/// One choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub prefill_workers: u16,
    pub decode_workers: u16,
    pub batch: u16,
    /// The alternative `Q4_K` / `Q6_K` prompt kernels.
    pub fast_kquant: bool,
}

/// What was asked for by hand.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Manual {
    pub prefill_workers: Option<u16>,
    pub decode_workers: Option<u16>,
    pub batch: Option<u16>,
    pub fast_kquant: Option<bool>,
}

impl Plan {
    /// This plan with every manual choice in its place.
    #[must_use]
    pub fn overridden(self, manual: Manual) -> Plan {
        Plan {
            prefill_workers: manual.prefill_workers.unwrap_or(self.prefill_workers),
            decode_workers: manual.decode_workers.unwrap_or(self.decode_workers),
            batch: manual.batch.unwrap_or(self.batch),
            fast_kquant: manual.fast_kquant.unwrap_or(self.fast_kquant),
        }
    }

    fn valid(self) -> bool {
        let workers = 1..=MAX_WORKERS;
        workers.contains(&self.prefill_workers)
            && workers.contains(&self.decode_workers)
            && BATCHES.contains(&self.batch)
    }
}

/// Why a stored profile is not used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    /// Not text, not this format or version, cut short, or altered.
    Damaged,
    /// Made under a different value of this [`Identity`] field.
    Stale(&'static str),
}

/// FNV-1a: finds accidental damage and tells models apart; not a signature.
#[must_use]
pub fn fnv1a(seed: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(seed, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
/// The usual seed of [`fnv1a`].
pub const FNV_SEED: u64 = 0xcbf2_9ce4_8422_2325;

struct Buffer<'a> {
    out: &'a mut [u8],
    len: usize,
}

impl Write for Buffer<'_> {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let end = self.len.checked_add(s.len()).ok_or(core::fmt::Error)?;
        self.out
            .get_mut(self.len..end)
            .ok_or(core::fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

/// Writes the profile into `out` and returns its length; `None` if it does not
/// fit, a field has a line break, or the plan is out of range.
#[must_use]
pub fn encode(identity: &Identity<'_>, plan: Plan, out: &mut [u8]) -> Option<usize> {
    if !plan.valid() || identity.fields().iter().any(|f| f.1.contains(['\n', '\r'])) {
        return None;
    }
    let mut text = Buffer { out, len: 0 };
    writeln!(text, "{HEADER}").ok()?;
    for (name, value) in identity.fields() {
        writeln!(text, "{name}={value}").ok()?;
    }
    writeln!(text, "prefill_workers={}", plan.prefill_workers).ok()?;
    writeln!(text, "decode_workers={}", plan.decode_workers).ok()?;
    writeln!(text, "batch={}", plan.batch).ok()?;
    writeln!(text, "fast_kquant={}", u8::from(plan.fast_kquant)).ok()?;
    let check = fnv1a(FNV_SEED, text.out.get(..text.len)?);
    writeln!(text, "check={check:016x}").ok()?;
    Some(text.len)
}

/// The plan in `bytes`, if it is whole and was made under `identity`.
pub fn decode(bytes: &[u8], identity: &Identity<'_>) -> Result<Plan, Reject> {
    use Reject::{Damaged, Stale};
    if bytes.len() > MAX_PROFILE_BYTES {
        return Err(Damaged);
    }
    let text = core::str::from_utf8(bytes).map_err(|_| Damaged)?;
    let at = text.rfind("check=").ok_or(Damaged)?;
    let (body, check) = text.split_at(at);
    let check = check
        .strip_prefix("check=")
        .and_then(|c| c.strip_suffix('\n'))
        .filter(|c| c.len() == 16)
        .and_then(|c| u64::from_str_radix(c, 16).ok());
    if check != Some(fnv1a(FNV_SEED, body.as_bytes())) {
        return Err(Damaged);
    }
    let mut lines = body.split_terminator('\n');
    if lines.next() != Some(HEADER) {
        return Err(Damaged);
    }
    let mut value = |name: &str| {
        lines
            .next()
            .and_then(|l| l.strip_prefix(name))
            .and_then(|l| l.strip_prefix('='))
            .ok_or(Damaged)
    };
    // Every field is read before any is judged, so damage is called damage.
    let mut stale = None;
    for (name, now) in identity.fields() {
        if value(name)? != now && stale.is_none() {
            stale = Some(name);
        }
    }
    let number = |text: &str| text.parse::<u16>().map_err(|_| Damaged);
    let plan = Plan {
        prefill_workers: number(value("prefill_workers")?)?,
        decode_workers: number(value("decode_workers")?)?,
        batch: number(value("batch")?)?,
        fast_kquant: match value("fast_kquant")? {
            "0" => false,
            "1" => true,
            _ => return Err(Damaged),
        },
    };
    if lines.next().is_some() || !plan.valid() {
        return Err(Damaged);
    }
    match stale {
        Some(field) => Err(Stale(field)),
        None => Ok(plan),
    }
}

/// Which speed a candidate is measured by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measure {
    /// Reading a prompt.
    Prefill,
    /// Writing tokens.
    Decode,
}

/// What [`tune`] chose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuned {
    pub plan: Plan,
    pub measured: u32,
    /// Whether every candidate fit in the budget.
    pub complete: bool,
}

/// What may be tried; the start plan's values need not be among them.
#[derive(Clone, Copy, Debug)]
pub struct Candidates<'a> {
    pub workers: &'a [u16],
    pub batches: &'a [u16],
    /// Whether the model has weights the alternative kernels serve.
    pub kquant: bool,
}

/// One change at a time from `start`: prompt workers, chunk, kernels, then
/// writing workers. `speed` measures a plan (higher is better, `None`: it
/// failed); `now` is a clock in milliseconds. No measurement is started that
/// would pass `budget_ms` if it took as long as the longest so far.
pub fn tune(
    start: Plan,
    candidates: &Candidates<'_>,
    budget_ms: u64,
    now: &mut dyn FnMut() -> u64,
    speed: &mut dyn FnMut(Plan, Measure) -> Option<u64>,
) -> Tuned {
    let begun = now();
    let mut longest = 0u64;
    let mut out = Tuned {
        plan: start,
        measured: 0,
        complete: true,
    };
    let mut timed = |plan: Plan, what: Measure, out: &mut Tuned| -> Option<u64> {
        let before = now();
        if before.saturating_sub(begun).saturating_add(longest) >= budget_ms {
            out.complete = false;
            return None;
        }
        let rate = speed(plan, what);
        longest = longest.max(now().saturating_sub(before));
        out.measured += 1;
        rate
    };
    let better = |rate: u64, held: u64| {
        u128::from(rate) * 100 > u128::from(held) * u128::from(100 + MARGIN_PERCENT)
    };

    if let Some(mut held) = timed(out.plan, Measure::Prefill, &mut out) {
        for &n in candidates.workers {
            let plan = Plan {
                prefill_workers: n,
                ..out.plan
            };
            if plan == out.plan || !plan.valid() {
                continue;
            }
            if let Some(rate) = timed(plan, Measure::Prefill, &mut out) {
                if better(rate, held) {
                    (held, out.plan) = (rate, plan);
                }
            }
        }
        for &batch in candidates.batches {
            let plan = Plan { batch, ..out.plan };
            if plan == out.plan || !plan.valid() {
                continue;
            }
            if let Some(rate) = timed(plan, Measure::Prefill, &mut out) {
                if better(rate, held) {
                    (held, out.plan) = (rate, plan);
                }
            }
        }
        if candidates.kquant {
            let plan = Plan {
                fast_kquant: !out.plan.fast_kquant,
                ..out.plan
            };
            if let Some(rate) = timed(plan, Measure::Prefill, &mut out) {
                if better(rate, held) {
                    out.plan = plan;
                }
            }
        }
    }
    if let Some(mut held) = timed(out.plan, Measure::Decode, &mut out) {
        for &n in candidates.workers {
            let plan = Plan {
                decode_workers: n,
                ..out.plan
            };
            if plan == out.plan || !plan.valid() {
                continue;
            }
            if let Some(rate) = timed(plan, Measure::Decode, &mut out) {
                if better(rate, held) {
                    (held, out.plan) = (rate, plan);
                }
            }
        }
    }
    out
}
