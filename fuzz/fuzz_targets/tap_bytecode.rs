//! Any bytes as an app's program: read, verified and, if accepted, run within
//! small limits. The first byte says whether the rest is the program itself or
//! changes to a compiled one; in both the header is made to fit, so that the
//! bytes behind it are read.
#![no_main]
use std::rc::Rc;
use std::sync::OnceLock;

use applang::builtins::HostCall;
use applang::program::USES;
use applang::verify::{from_bytes, to_bytes};
use applang::vm::{Entry, Host, Limits, Run, Vm};
use applang::Value;
use libfuzzer_sys::fuzz_target;
use persist::codec::crc32;

const SOURCE: &str = r#"app "Seed"
uses storage, time, ai, network, telemetry

state n = 0
state list = [1, 2.5, "a"]
state map = {"k": 1}

fn twice(x):
    return x * 2

view:
    text(str(n))
    for item in list:
        text(str(item))
    button("Add", add)
    grid(2):
        buttons("1 2", press)
    input(n)

on add():
    n += twice(1)
    while n < 5:
        n += 1
    list = append(list, n)
    map["z"] = now()
    ask("hi")

on press(key):
    if key == "1" and n > 0 or not n:
        n = -n

test "adds":
    tap("Add")
    enter(n, 3)
    expect(n == 3)
"#;

fn base() -> &'static [u8] {
    static BASE: OnceLock<Vec<u8>> = OnceLock::new();
    BASE.get_or_init(|| {
        let bytes = to_bytes(&applang::compile(SOURCE).expect("the seed compiles"));
        let mut again = bytes.clone();
        seal(&mut again);
        assert_eq!(bytes, again, "the header is sealed as the crate does it");
        bytes
    })
}

/// Length and checksum of a program's header.
fn seal(bytes: &mut [u8]) {
    if bytes.len() < 14 {
        return;
    }
    let length = (bytes.len() as u32).to_le_bytes();
    bytes[6..10].copy_from_slice(&length);
    let mut covered = bytes[..10].to_vec();
    covered.extend_from_slice(&bytes[14..]);
    let crc = crc32(&covered).to_le_bytes();
    bytes[10..14].copy_from_slice(&crc);
}

struct Answers(u8);

impl Host for Answers {
    fn call(&mut self, _: HostCall, _: &[Value]) -> Result<Value, String> {
        self.0 = self.0.wrapping_add(1);
        match self.0 % 4 {
            0 => Ok(Value::Int(i64::MAX)),
            1 => Ok(Value::Float(-0.5)),
            2 => Ok(Value::text("words")),
            _ => Err("no".repeat(200)),
        }
    }
}

fn drive(vm: &mut Vm, entry: Entry, argument: Value) {
    vm.start(entry, argument);
    let mut host = Answers(0);
    // The fuel bounds the slices.
    while vm.run(97, &mut host) == Run::Paused {}
}

fuzz_target!(|data: &[u8]| {
    let Some((&how, rest)) = data.split_first() else {
        return;
    };
    let bytes = if how % 2 == 0 {
        let mut bytes = rest.to_vec();
        seal(&mut bytes);
        bytes
    } else {
        // Each three bytes put one byte somewhere in the compiled program.
        let mut bytes = base().to_vec();
        for edit in rest.as_chunks::<3>().0.iter().take(16) {
            let at = usize::from(u16::from_le_bytes([edit[0], edit[1]])) % bytes.len();
            bytes[at] = edit[2];
        }
        seal(&mut bytes);
        bytes
    };
    let Ok(program) = from_bytes(&bytes) else {
        return;
    };
    assert_eq!(from_bytes(&to_bytes(&program)).as_ref(), Ok(&program));
    let program = Rc::new(program);
    let limits = Limits {
        fuel: 20_000,
        memory: 64 << 10,
        calls: 8,
        widgets: 32,
        depth: 4,
        text: 1024,
        items: 128,
    };
    let allowed: Vec<_> = USES.iter().map(|u| u.1).collect();
    let Ok(mut vm) = Vm::new(Rc::clone(&program), &allowed, limits) else {
        panic!("a program from_bytes accepted is refused");
    };
    drive(&mut vm, Entry::Init, Value::None);
    drive(&mut vm, Entry::View, Value::None);
    for index in 0..program.events.len().min(8) {
        drive(&mut vm, Entry::Event(index as u16), Value::text("1"));
        drive(&mut vm, Entry::View, Value::None);
    }
    for index in 0..program.tests.len().min(4) {
        drive(&mut vm, Entry::Test(index as u16), Value::None);
    }
    // A paused entry that is written to and abandoned.
    vm.start(Entry::View, Value::None);
    let _ = vm.run(3, &mut Answers(0));
    let _ = vm.set_state(0, Value::list(vec![Value::Int(1); 4]));
    vm.cancel();
    let (held, _) = vm.memory();
    assert!(held <= limits.memory * 2, "{held} bytes held");
});
