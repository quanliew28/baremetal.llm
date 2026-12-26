//! The stored forms: a profile per goal and context class, and the plans
//! refused for an identity. Both end in a checksum and are decoded strictly.

use alloc::vec::Vec;
use core::fmt::{self, Write};

use crate::{
    decode, fnv1a, ContextClass, Goal, Identity, Plan, Reject, FNV_SEED, MAX_PROFILE_BYTES,
    MAX_REFUSED,
};

const PROFILE: &str = "bmllm-tune 2";
const REFUSED: &str = "bmllm-refused 1";
/// A list of refused plans is never longer than this.
pub const MAX_REFUSED_BYTES: usize = 4096;

/// A header and the identity, then lines, then `check=`.
pub(crate) struct Out<'a> {
    out: &'a mut [u8],
    len: usize,
}

impl Write for Out<'_> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let end = self.len.checked_add(s.len()).ok_or(fmt::Error)?;
        self.out
            .get_mut(self.len..end)
            .ok_or(fmt::Error)?
            .copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

impl<'a> Out<'a> {
    pub(crate) fn new(out: &'a mut [u8], header: &str, identity: &Identity<'_>) -> Option<Self> {
        if identity.fields().iter().any(|f| f.1.contains(['\n', '\r'])) {
            return None;
        }
        let mut text = Out { out, len: 0 };
        writeln!(text, "{header}").ok()?;
        for (name, value) in identity.fields() {
            writeln!(text, "{name}={value}").ok()?;
        }
        Some(text)
    }
}

/// Adds the checksum and returns the length.
pub(crate) fn seal(mut text: Out<'_>) -> Option<usize> {
    let check = fnv1a(FNV_SEED, text.out.get(..text.len)?);
    writeln!(text, "check={check:016x}").ok()?;
    Some(text.len)
}

/// The lines after the identity of a whole file with this header, and the
/// first identity field that differs, for the caller to judge once the rest
/// has been read.
pub(crate) fn open<'a>(
    bytes: &'a [u8],
    max: usize,
    header: &str,
    identity: &Identity<'_>,
) -> Result<(core::str::SplitTerminator<'a, char>, Option<&'static str>), Reject> {
    use Reject::Damaged;
    if bytes.len() > max {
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
    if lines.next() != Some(header) {
        return Err(Damaged);
    }
    let mut stale = None;
    for (name, now) in identity.fields() {
        let value = field(&mut lines, name).ok_or(Damaged)?;
        if value != now && stale.is_none() {
            stale = Some(name);
        }
    }
    Ok((lines, stale))
}

pub(crate) fn field<'a>(lines: &mut impl Iterator<Item = &'a str>, name: &str) -> Option<&'a str> {
    lines.next()?.strip_prefix(name)?.strip_prefix('=')
}

pub(crate) fn write_plan(out: &mut impl Write, p: Plan) -> fmt::Result {
    write!(
        out,
        "{},{},{},{}",
        p.prefill_workers,
        p.decode_workers,
        p.batch,
        u8::from(p.fast_kquant)
    )
}

/// The four comma fields of a plan. A refused or logged plan may hold a chunk
/// set by hand, so only zeros are turned away here.
pub(crate) fn plan_from<'a>(next: &mut impl FnMut() -> Option<&'a str>) -> Option<Plan> {
    let mut number = || next()?.parse::<u16>().ok().filter(|&n| n > 0);
    let (prefill_workers, decode_workers, batch) = (number()?, number()?, number()?);
    let fast_kquant = match next()? {
        "0" => false,
        "1" => true,
        _ => return None,
    };
    Some(Plan {
        prefill_workers,
        decode_workers,
        batch,
        fast_kquant,
    })
}

/// Writes the profile of one goal and context class into `out`; `None` if it
/// does not fit or the plan or identity cannot be stored.
#[must_use]
pub fn encode_goal(
    identity: &Identity<'_>,
    goal: Goal,
    context: ContextClass,
    plan: Plan,
    out: &mut [u8],
) -> Option<usize> {
    if !plan.valid() {
        return None;
    }
    let mut text = Out::new(out, PROFILE, identity)?;
    writeln!(text, "goal={}", goal.name()).ok()?;
    writeln!(text, "context={}", context.name()).ok()?;
    text.write_str("plan=").ok()?;
    write_plan(&mut text, plan).ok()?;
    text.write_char('\n').ok()?;
    seal(text).filter(|&n| n <= MAX_PROFILE_BYTES)
}

/// The stored plan for this goal and context class. A profile of another is
/// `Stale("goal")` or `Stale("context")`. A file of the older format, made by
/// [`crate::encode`], measured reading and writing speed and no class: it is
/// read for [`Goal::Throughput`] and [`Goal::LowLatency`] only.
pub fn decode_goal(
    bytes: &[u8],
    identity: &Identity<'_>,
    goal: Goal,
    context: ContextClass,
) -> Result<Plan, Reject> {
    use Reject::{Damaged, Stale};
    if bytes.starts_with(b"bmllm-tune 1\n") {
        let plan = decode(bytes, identity)?;
        return match goal {
            Goal::Throughput | Goal::LowLatency => Ok(plan),
            _ => Err(Stale("goal")),
        };
    }
    let (mut lines, mut stale) = open(bytes, MAX_PROFILE_BYTES, PROFILE, identity)?;
    let stored_goal = field(&mut lines, "goal")
        .and_then(Goal::from_name)
        .ok_or(Damaged)?;
    let stored_context = field(&mut lines, "context")
        .and_then(ContextClass::from_name)
        .ok_or(Damaged)?;
    let mut parts = field(&mut lines, "plan").ok_or(Damaged)?.split(',');
    let plan = plan_from(&mut || parts.next()).ok_or(Damaged)?;
    if parts.next().is_some() || lines.next().is_some() || !plan.valid() {
        return Err(Damaged);
    }
    if stored_goal != goal {
        stale = stale.or(Some("goal"));
    } else if stored_context != context {
        stale = stale.or(Some("context"));
    }
    stale.map_or(Ok(plan), |field| Err(Stale(field)))
}

/// Writes the plans refused for this identity; `None` if they do not fit or
/// there are more than [`MAX_REFUSED`].
#[must_use]
pub fn encode_refused(identity: &Identity<'_>, plans: &[Plan], out: &mut [u8]) -> Option<usize> {
    if plans.len() > MAX_REFUSED {
        return None;
    }
    let mut text = Out::new(out, REFUSED, identity)?;
    for &plan in plans {
        write_plan(&mut text, plan).ok()?;
        text.write_char('\n').ok()?;
    }
    seal(text).filter(|&n| n <= MAX_REFUSED_BYTES)
}

pub fn decode_refused(bytes: &[u8], identity: &Identity<'_>) -> Result<Vec<Plan>, Reject> {
    let (lines, stale) = open(bytes, MAX_REFUSED_BYTES, REFUSED, identity)?;
    let mut plans = Vec::new();
    for line in lines {
        let mut parts = line.split(',');
        let plan = plan_from(&mut || parts.next());
        match plan {
            Some(plan) if parts.next().is_none() && plans.len() < MAX_REFUSED => plans.push(plan),
            _ => return Err(Reject::Damaged),
        }
    }
    stale.map_or(Ok(plans), |field| Err(Reject::Stale(field)))
}
