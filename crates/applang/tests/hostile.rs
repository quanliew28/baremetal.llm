//! Damaged bytes and programs, and every function with every kind of value.
mod vm_support;

use std::rc::Rc;

use applang::builtins::{Builtin, HostCall, BUILTINS};
use applang::program::{Op, Program, Use, USES};
use applang::verify::{from_bytes, to_bytes, verify};
use applang::vm::{Entry, Limits, Run, Vm};
use applang::widgets::{Widget, WIDGETS};
use applang::Value;
use vm_support::*;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

/// Programs with loops, calls, widgets, tests and functions of the machine.
fn programs() -> Vec<Program> {
    let mut b = Build::new()
        .uses(&[Use::Time])
        .states(&["n", "items", "name"]);
    let (plus, words, empty) = (b.text("+"), b.text("a b"), b.text(""));
    let half = b.float(0.5);
    let twice = b.function(func(
        "twice",
        1,
        1,
        vec![O::LoadLocal(0), O::LoadLocal(0), O::Add, O::Return],
    ));
    let press = b.event(
        "press",
        1,
        vec![
            O::LoadState(1),
            O::LoadLocal(0),
            O::Call(twice),
            O::Builtin(Builtin::Append, 2),
            O::StoreState(1),
            O::Host(HostCall::Now, 0),
            O::Pop,
        ],
    );
    let add = b.event(
        "add",
        0,
        vec![
            O::Int(0),
            O::Int(5),
            O::Builtin(Builtin::Range, 2),
            O::Iterate,
            O::Next(10),
            O::LoadState(0),
            O::Add,
            O::StoreState(0),
            O::Jump(4),
            O::Pop,
        ],
    );
    let view = vec![
        O::None,
        O::Widget(W::Card),
        plus,
        O::Int(i32::from(add)),
        O::None,
        O::None,
        O::Widget(W::Button),
        words,
        O::Int(i32::from(press)),
        O::None,
        O::None,
        O::Widget(W::Buttons),
        O::LoadState(1),
        O::Int(i32::from(press)),
        O::Widget(W::List),
        O::Int(2),
        O::None,
        O::Widget(W::Input),
        O::Close,
        O::LoadState(0),
        half,
        O::Mul,
        O::Widget(W::Progress),
    ];
    let mut b = b.view(view).init(vec![
        O::Int(0),
        O::StoreState(0),
        O::List(0),
        O::StoreState(1),
        empty,
        O::StoreState(2),
    ]);
    let a = b.text("a");
    b.test(
        "t",
        vec![
            plus,
            O::Tap,
            a,
            O::Tap,
            O::Int(2),
            words,
            O::Enter,
            O::LoadState(0),
            O::Int(10),
            O::Eq,
            O::Expect,
        ],
    );
    let full = b.0;

    let mut b = Build::new().states(&["r"]);
    let (k, sum, text) = (b.text("k"), b.text("1+2*sqrt(16)"), b.text("x,y,z"));
    let comma = b.text(",");
    b.event(
        "e",
        1,
        vec![
            k,
            sum,
            O::Builtin(Builtin::Calc, 1),
            text,
            comma,
            O::Builtin(Builtin::Split, 2),
            O::Int(1),
            comma,
            O::SetIndex,
            O::Builtin(Builtin::Sort, 1),
            O::Builtin(Builtin::Join, 1),
            O::Int(0),
            O::Index,
            O::True,
            O::JumpIfTrueKeep(16),
            O::False,
            O::List(3),
            O::Map(0),
            O::Dup,
            O::Eq,
            O::List(2),
            O::Map(1),
            O::StoreState(0),
        ],
    );
    vec![full, b.0]
}

const SMALL: Limits = Limits {
    fuel: 3000,
    memory: 64 << 10,
    calls: 8,
    widgets: 32,
    depth: 6,
    text: 1024,
    items: 64,
};

/// Every entry of the program, to its end.
fn run_all(program: &Rc<Program>) {
    let allowed: Vec<Use> = USES.iter().map(|u| u.1).collect();
    let mut vm = Vm::new(program.clone(), &allowed, SMALL).unwrap();
    let mut entries = vec![Entry::Init, Entry::View];
    entries.extend((0..program.events.len()).map(|i| Entry::Event(i as u16)));
    entries.extend((0..program.tests.len()).map(|i| Entry::Test(i as u16)));
    entries.push(Entry::View);
    let mut host = TestHost::default();
    for entry in entries {
        vm.start(entry, Value::text("a"));
        let mut slices = 0;
        while vm.run(64, &mut host) == Run::Paused {
            slices += 1;
            assert!(slices <= SMALL.fuel, "no end");
        }
        assert!(vm.memory().1 <= SMALL.memory);
    }
}

#[test]
fn the_programs_themselves_run() {
    for program in programs() {
        assert_eq!(verify(&program), Ok(()));
        let mut vm = Vm::new(Rc::new(program.clone()), &[Use::Time], Limits::default()).unwrap();
        for entry in [Entry::Init, Entry::View] {
            assert_eq!(go(&mut vm, entry), Run::Done);
        }
        for i in 0..program.events.len() {
            vm.start(Entry::Event(i as u16), Value::text("a"));
            assert_eq!(finish(&mut vm, &mut TestHost::default()), Run::Done);
        }
        for i in 0..program.tests.len() {
            assert_eq!(go(&mut vm, Entry::Test(i as u16)), Run::Done);
        }
    }
}

#[test]
fn every_flipped_bit_is_refused() {
    for program in programs() {
        let bytes = to_bytes(&program);
        assert_eq!(from_bytes(&bytes).as_ref(), Ok(&program));
        for bit in 0..bytes.len() * 8 {
            let mut bad = bytes.clone();
            bad[bit / 8] ^= 1 << (bit % 8);
            assert!(from_bytes(&bad).is_err(), "bit {bit}");
        }
    }
}

/// Gives `bytes` the length and checksum that they need to be looked into.
fn seal(bytes: &mut [u8]) {
    if bytes.len() < 14 {
        return;
    }
    let length = bytes.len() as u32;
    bytes[6..10].copy_from_slice(&length.to_le_bytes());
    let mut crc = !0u32;
    for (i, &byte) in bytes.iter().enumerate() {
        if !(10..14).contains(&i) {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
            }
        }
    }
    bytes[10..14].copy_from_slice(&(!crc).to_le_bytes());
}

#[test]
fn changed_bytes_are_refused_or_run_to_an_end() {
    let bases: Vec<Vec<u8>> = programs().iter().map(to_bytes).collect();
    let mut random = Random(0x1234_5678_9abc_def1);
    let mut read = 0;
    for i in 0..200_000 {
        let mut bytes = bases[i % bases.len()].clone();
        for _ in 0..1 + random.below(4) {
            let at = random.below(bytes.len());
            match random.below(8) {
                0 => bytes[at] = random.below(256) as u8,
                1 => bytes[at] = bytes[at].wrapping_add(1),
                2 => bytes[at] = bytes[at].wrapping_sub(1),
                3 => bytes[at] ^= 1 << random.below(8),
                4 => bytes[at] = 0xff,
                5 => bytes.insert(at, random.below(43) as u8),
                6 => drop(bytes.remove(at)),
                _ => bytes.truncate(at.max(14)),
            }
        }
        // Now and then without the checksum put right.
        if random.below(16) != 0 {
            seal(&mut bytes);
        }
        if let Ok(program) = from_bytes(&bytes) {
            assert_eq!(to_bytes(&program), bytes);
            read += 1;
            run_all(&Rc::new(program));
        }
    }
    println!("{read} of the changed programs could be run");
    assert!(read > 1000);
}

fn any_op(random: &mut Random) -> Op {
    let n = random.below(8) as u16;
    let small = random.below(4) as u8;
    match random.below(46) {
        0 => O::Const(n),
        1 => O::Int(random.below(7) as i32 - 2),
        2 => O::None,
        3 => O::True,
        4 => O::False,
        5 => O::LoadLocal(small),
        6 => O::StoreLocal(small),
        7 => O::LoadState(small),
        8 => O::StoreState(small),
        9 => O::Pop,
        10 => O::Dup,
        11 => O::Add,
        12 => O::Sub,
        13 => O::Mul,
        14 => O::Div,
        15 => O::Mod,
        16 => O::Neg,
        17 => O::Not,
        18 => O::Eq,
        19 => O::Ne,
        20 => O::Lt,
        21 => O::Le,
        22 => O::Gt,
        23 => O::Ge,
        24 => O::Jump(random.below(30) as u16),
        25 => O::JumpIfFalse(random.below(30) as u16),
        26 => O::JumpIfFalseKeep(random.below(30) as u16),
        27 => O::JumpIfTrueKeep(random.below(30) as u16),
        28 => O::List(n % 4),
        29 => O::Map(n % 3),
        30 => O::Index,
        31 => O::SetIndex,
        32 => O::Iterate,
        33 => O::Next(random.below(30) as u16),
        34 => O::Call(n),
        35 => {
            let b = BUILTINS[random.below(BUILTINS.len())];
            O::Builtin(b.1, b.2 + random.below(usize::from(b.3 - b.2) + 1) as u8)
        }
        36 => O::Host(HostCall::Ask, 1),
        37 => O::Return,
        38 => O::Widget(WIDGETS[random.below(WIDGETS.len())].widget),
        39 => O::Close,
        40 => O::Tap,
        41 => O::Enter,
        42 => O::Expect,
        43 => O::Builtin(Builtin::Str, 1),
        44 => O::Widget(Widget::Gap),
        _ => O::Int(0),
    }
}

#[test]
fn changed_programs_are_refused_or_run_to_an_end() {
    let bases = programs();
    let mut random = Random(0xfeed_face_cafe_beef);
    let mut run = 0;
    for i in 0..100_000 {
        let mut program = bases[i % bases.len()].clone();
        for _ in 0..1 + random.below(5) {
            let f = random.below(program.functions.len());
            let function = &mut program.functions[f];
            let at = random.below(function.code.len());
            match random.below(6) {
                0 | 1 => function.code[at] = any_op(&mut random),
                2 => {
                    function.code.insert(at, any_op(&mut random));
                    function.lines.push(1);
                }
                3 if function.code.len() > 1 => {
                    function.code.remove(at);
                    function.lines.pop();
                }
                4 => {
                    let other = random.below(function.code.len());
                    function.code.swap(at, other);
                }
                _ => {
                    function.params = random.below(3) as u8;
                    function.locals = 8;
                }
            }
        }
        if verify(&program).is_ok() {
            run += 1;
            run_all(&Rc::new(program));
        }
    }
    println!("{run} of the changed programs could be run");
    assert!(run > 1000);
}

/// Values of every kind, with the awkward ones.
fn samples() -> Vec<Value> {
    let text = Value::text;
    let list = Value::list;
    vec![
        Value::None,
        Value::Bool(true),
        Value::Int(0),
        Value::Int(1),
        Value::Int(-1),
        Value::Int(i64::MAX),
        Value::Int(i64::MIN),
        Value::Float(2.5),
        Value::Float(-1e308),
        Value::Float(5e-324),
        text(""),
        text("é,√ 1"),
        text(&"long ".repeat(200)),
        list(vec![]),
        list(vec![Value::Int(3), Value::Int(1)]),
        list(vec![text("b"), Value::None]),
        Value::Map(Rc::new(vec![("é".into(), Value::Int(1))])),
    ]
}

/// Runs `op` on every choice of `n` of the samples, which come as states.
fn with_all(n: usize, view: bool, op: Op) {
    let samples = samples();
    let names: Vec<String> = (0..n).map(|i| format!("s{i}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut code: Vec<Op> = (0..n as u8).map(O::LoadState).collect();
    code.push(op);
    let program = if view {
        let mut b = Build::new().states(&names);
        if matches!(op, O::Widget(w) if WIDGETS[w as usize].holds) {
            code.push(O::Close);
        }
        b = b.view(code);
        b.0
    } else {
        let mut b = Build::new().states(&names);
        code.push(O::Pop);
        b.event("e", 0, code);
        b.0
    };
    let entry = if view { Entry::View } else { Entry::Event(0) };
    let mut vm = Vm::new(Rc::new(program), &[], SMALL).unwrap();
    let mut host = TestHost::default();
    for choice in 0..samples.len().pow(n as u32) {
        let mut rest = choice;
        for state in 0..n {
            assert!(vm.set_state(state, samples[rest % samples.len()].clone()));
            rest /= samples.len();
        }
        vm.start(entry, Value::None);
        finish(&mut vm, &mut host);
    }
}

#[test]
fn every_function_takes_any_value() {
    for &(_, builtin, fewest, most) in BUILTINS {
        for n in fewest..=most {
            with_all(usize::from(n), false, O::Builtin(builtin, n));
        }
    }
}

#[test]
fn every_instruction_takes_any_value() {
    for op in [O::Neg, O::Not] {
        with_all(1, false, op);
    }
    for op in [
        O::Add,
        O::Sub,
        O::Mul,
        O::Div,
        O::Mod,
        O::Eq,
        O::Lt,
        O::Index,
        O::Map(1),
    ] {
        with_all(2, false, op);
    }
    with_all(3, false, O::SetIndex);
}

#[test]
fn every_widget_takes_any_value() {
    use applang::widgets::{Param, Widget, WidgetInfo};
    // The values come from states; a state or handler is a number in the code.
    let run = |info: &WidgetInfo, values: &[Value]| {
        let shape = matches!(
            info.widget,
            Widget::Line | Widget::Rect | Widget::Circle | Widget::Label
        );
        let names: Vec<String> = (0..info.params.len()).map(|i| format!("s{i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut code = Vec::new();
        if shape {
            code.extend([O::Int(9), O::Widget(Widget::Canvas)]);
        }
        for (i, param) in info.params.iter().enumerate() {
            code.push(match param {
                Param::Value | Param::Option(_) => O::LoadState(i as u8),
                Param::State | Param::Handler | Param::OptionalHandler => O::Int(0),
            });
        }
        code.push(O::Widget(info.widget));
        if info.holds || shape {
            code.push(O::Close);
        }
        let mut build = Build::new().states(&names);
        build.event("e", 0, vec![]);
        let mut vm = Vm::new(Rc::new(build.view(code).0), &[], SMALL).unwrap();
        for (i, value) in values.iter().enumerate() {
            assert!(vm.set_state(i, value.clone()));
        }
        vm.start(Entry::View, Value::None);
        match finish(&mut vm, &mut TestHost::default()) {
            Run::Done => {
                let top = &vm.view()[0];
                let node = if shape { &top.children[0] } else { top };
                assert_eq!(node.widget, info.widget);
                assert_eq!(node.args.len(), info.params.len());
                true
            }
            Run::Trapped(trap) => {
                let broken = format!("{:?}", trap.fault).contains("broken");
                assert!(!broken, "{}: {values:?}: {trap:?}", info.name);
                false
            }
            Run::Paused => unreachable!(),
        }
    };
    let samples = samples();
    for info in WIDGETS {
        let mut drawn = 0;
        // All but one argument plain, that one anything.
        for base in [Value::None, Value::Int(1), Value::list(vec![Value::Int(1)])] {
            let plain: Vec<Value> = info
                .params
                .iter()
                .map(|p| match p {
                    Param::Value => base.clone(),
                    _ => Value::None,
                })
                .collect();
            drawn += usize::from(run(info, &plain));
            for at in 0..plain.len() {
                for sample in &samples {
                    let mut values = plain.clone();
                    values[at] = sample.clone();
                    drawn += usize::from(run(info, &values));
                }
            }
        }
        // And all of them anything at once.
        let mut random = Random(9);
        for _ in 0..2_000 {
            let values: Vec<Value> = info
                .params
                .iter()
                .map(|_| samples[random.below(samples.len())].clone())
                .collect();
            run(info, &values);
        }
        assert!(drawn > 0, "{} was never drawn", info.name);
    }
}
