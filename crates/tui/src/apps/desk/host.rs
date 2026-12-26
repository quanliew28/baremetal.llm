//! What an app may learn of the device, and what it may ask of the outside.

use alloc::string::String;

use applang::builtins::HostCall;
use applang::vm::Host;
use applang::Value;

use crate::guest::GuestContext;

/// What an app is given when the device cannot tell.
pub const UNKNOWN: &str = "unknown";

/// The device's readings. `None`: it cannot tell.
pub trait Sensors {
    /// Since the device started.
    fn seconds(&self) -> Option<f64>;
    fn temperature(&self) -> Option<f64>;
    /// Percent.
    fn battery(&self) -> Option<i64>;
    /// Bytes.
    fn memory_used(&self) -> Option<u64>;
    /// Bytes.
    fn memory_total(&self) -> Option<u64>;
}

/// What the platform tells a guest: the clock, the temperature and the heap.
impl Sensors for GuestContext {
    fn seconds(&self) -> Option<f64> {
        Some(self.now_ns as f64 / 1e9)
    }
    fn temperature(&self) -> Option<f64> {
        self.temp_mc.map(|mc| f64::from(mc) / 1000.0)
    }
    fn battery(&self) -> Option<i64> {
        self.battery_percent.map(i64::from)
    }
    fn memory_used(&self) -> Option<u64> {
        (self.heap_total > 0).then(|| self.heap_total.saturating_sub(self.heap_free))
    }
    fn memory_total(&self) -> Option<u64> {
        (self.heap_total > 0).then_some(self.heap_total)
    }
}

/// Answers `ask` and `fetch`. A reply that comes later goes to the app by
/// [`app_host::manager::Manager::deliver`].
pub type Outside = fn(HostCall, &[Value]) -> Result<Value, String>;

/// The [`Outside`] until another is set.
pub fn refuse(call: HostCall, _: &[Value]) -> Result<Value, String> {
    Err(String::from(match call {
        HostCall::Ask => "asking the model is not possible yet",
        HostCall::Fetch => "fetching pages is not possible yet",
        _ => "this is not possible",
    }))
}

pub(super) struct DeskHost<'a> {
    pub sensors: &'a dyn Sensors,
    pub outside: Outside,
}

impl Host for DeskHost<'_> {
    fn call(&mut self, call: HostCall, args: &[Value]) -> Result<Value, String> {
        let whole = |n: u64| Value::Int(i64::try_from(n).unwrap_or(i64::MAX));
        let s = self.sensors;
        let found = match call {
            HostCall::Now => s.seconds().map(Value::Float),
            HostCall::Temperature => s.temperature().map(Value::Float),
            HostCall::Battery => s.battery().map(Value::Int),
            HostCall::MemoryUsed => s.memory_used().map(whole),
            HostCall::MemoryTotal => s.memory_total().map(whole),
            HostCall::Ask | HostCall::Fetch => return (self.outside)(call, args),
        };
        Ok(found.unwrap_or_else(|| Value::text(UNKNOWN)))
    }
}
