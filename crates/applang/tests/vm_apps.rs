//! The sample apps, compiled and run by the machine.
mod vm_support;

use std::rc::Rc;

use applang::compile;
use applang::program::{Use, USES};
use applang::verify::{from_bytes, to_bytes, verify};
use applang::vm::{Entry, Fault, Host, Limits, Run, Vm};
use applang::Value;
use vm_support::*;

/// A platform with a clock that goes on and readings that stand still.
#[derive(Default)]
struct Platform(f64);

impl Host for Platform {
    fn call(&mut self, call: applang::builtins::HostCall, _: &[Value]) -> Result<Value, String> {
        use applang::builtins::HostCall as H;
        Ok(match call {
            H::Now => {
                self.0 += 0.25;
                Value::Float(self.0)
            }
            H::Temperature => Value::Float(36.5),
            H::Battery => Value::Int(80),
            H::MemoryUsed => Value::Int(1 << 30),
            H::MemoryTotal => Value::Int(6 << 30),
            H::Ask | H::Fetch => Value::None,
        })
    }
}

#[test]
fn every_sample_app_runs_and_passes_its_tests() {
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/apps");
    let allowed: Vec<Use> = USES.iter().map(|u| u.1).collect();
    let (mut apps, mut tests) = (0, 0);
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "tap") {
            continue;
        }
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let source = std::fs::read_to_string(&path).unwrap();
        let program = compile(&source).unwrap_or_else(|d| panic!("{name}: {d:?}"));
        assert_eq!(verify(&program), Ok(()), "{name}");
        let bytes = to_bytes(&program);
        assert_eq!(from_bytes(&bytes).as_ref(), Ok(&program), "{name}");
        let mut vm = Vm::new(Rc::new(program), &allowed, Limits::default()).unwrap();
        let mut host = Platform::default();
        let mut run = |vm: &mut Vm, entry| {
            vm.start(entry, Value::None);
            assert_eq!(finish(vm, &mut host), Run::Done, "{name}: {entry:?}");
        };
        run(&mut vm, Entry::Init);
        run(&mut vm, Entry::View);
        assert!(!vm.view().is_empty(), "{name}");
        for i in 0..vm.program().tests.len() {
            run(&mut vm, Entry::Test(i as u16));
            tests += 1;
        }
        apps += 1;
    }
    assert!(apps >= 12 && tests >= apps, "{apps} apps, {tests} tests");
    println!("{apps} apps, {tests} tests");
}

fn run_source(source: &str) -> (Vm, Run) {
    let program = compile(source).unwrap_or_else(|d| panic!("{d:?}"));
    let mut vm = Vm::new(Rc::new(program), &[], Limits::default()).unwrap();
    let run = go(&mut vm, Entry::Init);
    (vm, run)
}

#[test]
fn in_takes_a_list_a_map_or_a_text() {
    let (vm, run) = run_source(
        "app \"t\"\n\
         state a = 2 in [1, 2]\n\
         state b = \"k\" in {\"k\": 1}\n\
         state c = \"ell\" in \"hello\"\n\
         state d = 3 in [1, 2]\n\
         view:\n    text(a)\n",
    );
    assert_eq!(run, Run::Done);
    for (state, want) in [("a", true), ("b", true), ("c", true), ("d", false)] {
        assert_eq!(vm.state(state), Some(&Value::Bool(want)), "{state}");
    }
}

#[test]
fn a_long_list_is_built_in_parts() {
    let items: Vec<String> = (0..4096).map(|i| i.to_string()).collect();
    let source = format!(
        "app \"t\"\nstate l = [{}]\nstate n = sum(l)\nview:\n    text(n)\n",
        items.join(",")
    );
    let (vm, run) = run_source(&source);
    assert_eq!(run, Run::Done);
    assert_eq!(vm.state("n"), Some(&Value::Int(4095 * 4096 / 2)));
    assert!(vm.spent() < 100_000, "{}", vm.spent());
}

#[test]
fn a_local_not_set_on_the_way_taken_is_none() {
    let source = "app \"t\"\nfn f(x):\n    if x:\n        y = 1\n    return y\n\
                  state a = f(false)\nview:\n    text(a)\n";
    let (vm, run) = run_source(source);
    assert_eq!(run, Run::Done);
    assert_eq!(vm.state("a"), Some(&Value::None));
}

#[test]
fn a_fault_names_its_line() {
    let (_, run) = run_source("app \"t\"\nstate a = 1\nstate b = a + \"x\"\nview:\n    text(b)\n");
    let trap = trapped(run);
    assert_eq!(trap.line, 3);
    assert!(matches!(trap.fault, Fault::Type(m) if m.contains("use str(...)")));
}
