//! The tools of all toolboxes by name, and the only way to run one.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::context;
use crate::policy::Caps;
use crate::schema::{self, Field};
use crate::tools::{ToolError, ToolSpec, Toolbox, Work};
use crate::Value;

/// Names longer than this are not compared letter by letter.
const MAX_NAME: usize = 64;

/// Two toolboxes, or one twice, offer this name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Duplicate(pub &'static str);

#[derive(Debug)]
struct Running {
    toolbox: usize,
    output: &'static [Field],
    deadline_ns: u64,
}

pub struct Registry {
    boxes: Vec<Box<dyn Toolbox>>,
    running: Option<Running>,
}

impl core::fmt::Debug for Registry {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Registry")
            .field("toolboxes", &self.boxes.len())
            .field("running", &self.running)
            .finish()
    }
}

impl Registry {
    pub fn new(boxes: Vec<Box<dyn Toolbox>>) -> Result<Self, Duplicate> {
        let mut seen: Vec<&'static str> = Vec::new();
        for spec in boxes.iter().flat_map(|b| b.specs()) {
            if seen.contains(&spec.name) {
                return Err(Duplicate(spec.name));
            }
            seen.push(spec.name);
        }
        Ok(Self {
            boxes,
            running: None,
        })
    }

    pub fn specs(&self) -> impl Iterator<Item = &ToolSpec> {
        self.boxes.iter().flat_map(|b| b.specs())
    }

    pub fn find(&self, name: &str) -> Option<&ToolSpec> {
        self.specs().find(|s| s.name == name)
    }

    /// Checks the name, the arguments and the capabilities, in this order,
    /// then begins the call. A call still running is cancelled first.
    pub fn call(
        &mut self,
        name: &str,
        input: &Value,
        granted: Caps,
        now_ns: u64,
    ) -> Result<Work, ToolError> {
        self.cancel();
        let (toolbox, spec) = self
            .boxes
            .iter()
            .enumerate()
            .find_map(|(i, b)| b.specs().iter().find(|s| s.name == name).map(|s| (i, *s)))
            .ok_or(ToolError::UnknownTool)?;
        let input =
            schema::check(spec.input, input).map_err(|e| ToolError::BadArgument(e.to_string()))?;
        if !granted.contains(spec.needs) {
            return Err(ToolError::Denied(spec.needs.without(granted)));
        }
        let owner = self.boxes.get_mut(toolbox).ok_or(ToolError::UnknownTool)?;
        match owner.begin(&spec, &input, now_ns)? {
            Work::Done(value) => checked(spec.output, value).map(Work::Done),
            Work::Running => {
                self.running = Some(Running {
                    toolbox,
                    output: spec.output,
                    deadline_ns: now_ns.saturating_add(spec.budget_ns),
                });
                Ok(Work::Running)
            }
        }
    }

    /// Goes on with the running call. Past its time it is cancelled.
    pub fn poll(&mut self, now_ns: u64) -> Result<Work, ToolError> {
        let Some(running) = &self.running else {
            return Err(ToolError::Cancelled);
        };
        if now_ns > running.deadline_ns {
            self.cancel();
            return Err(ToolError::TimedOut);
        }
        let (toolbox, output) = (running.toolbox, running.output);
        let Some(owner) = self.boxes.get_mut(toolbox) else {
            return Err(ToolError::Cancelled);
        };
        let work = owner.poll(now_ns);
        if !matches!(work, Ok(Work::Running)) {
            self.running = None;
        }
        match work? {
            Work::Done(value) => checked(output, value).map(Work::Done),
            Work::Running => Ok(Work::Running),
        }
    }

    pub fn cancel(&mut self) {
        if let Some(running) = self.running.take() {
            if let Some(owner) = self.boxes.get_mut(running.toolbox) {
                owner.cancel();
            }
        }
    }

    /// Gives the running call this much more time: the platform was paused.
    pub fn postpone(&mut self, by_ns: u64) {
        if let Some(running) = &mut self.running {
            running.deadline_ns = running.deadline_ns.saturating_add(by_ns);
        }
    }

    /// The name most like `name` among `among`.
    pub fn nearest<'a>(name: &str, among: impl Iterator<Item = &'a str>) -> Option<&'a str> {
        among.min_by_key(|other| distance(name, other))
    }

    /// The text of a result for the model, at most `limit` bytes.
    pub fn result_text(value: &Value, limit: usize) -> String {
        context::render(value, limit)
    }

    /// What went wrong, for the model, at most `limit` bytes.
    pub fn error_text(error: &ToolError, nearest: Option<&str>, limit: usize) -> String {
        let text = match error {
            ToolError::UnknownTool => match nearest {
                Some(near) => format!("error: unknown tool; did you mean {near}?"),
                None => "error: unknown tool".into(),
            },
            ToolError::BadArgument(what) => format!("error: bad argument: {what}"),
            ToolError::Denied(missing) => format!("error: not allowed; needs {missing:?}"),
            ToolError::Unsupported(what) => format!("error: unsupported: {what}"),
            ToolError::NotFound(what) => format!("error: not found: {what}"),
            ToolError::Failed(what) => format!("error: {what}"),
            ToolError::TimedOut => "error: timed out".into(),
            ToolError::Cancelled => "error: cancelled".into(),
        };
        context::plain(&text, limit)
    }
}

/// A result that is not what the tool declared is an error.
fn checked(output: &[Field], value: Value) -> Result<Value, ToolError> {
    schema::check(output, &value)
        .map_err(|e| ToolError::Failed(format!("the tool's result is not as declared: {e}")))?;
    Ok(value)
}

/// Edits from one name to the other.
fn distance(a: &str, b: &str) -> usize {
    let b: Vec<u8> = b.bytes().take(MAX_NAME).collect();
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.bytes().take(MAX_NAME).enumerate() {
        let mut diagonal = i;
        let mut left = i + 1;
        for (y, cell) in b.iter().zip(row.iter_mut().skip(1)) {
            let next = (diagonal + usize::from(x != *y))
                .min(left + 1)
                .min(*cell + 1);
            diagonal = *cell;
            *cell = next;
            left = next;
        }
        if let Some(first) = row.first_mut() {
            *first = i + 1;
        }
    }
    row.last().copied().unwrap_or(0)
}
