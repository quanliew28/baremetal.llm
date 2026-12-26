mod vm_support;

use applang::program::{Const, Event, Op, Program, Test, BYTECODE_VERSION, MAX_PROGRAM_BYTES};
use applang::verify::{from_bytes, to_bytes, verify, Invalid};
use applang::widgets::Widget;
use vm_support::*;

/// A program whose view, an event and a test hold `code` in turn.
fn with(role: &str, code: Vec<Op>) -> Result<(), Invalid> {
    let mut b = Build::new().states(&["s"]);
    b.text("t");
    b.event("e", 1, vec![]);
    let mut code = code;
    code.extend([O::None, O::Return]);
    match role {
        "init" => b.0.functions[0] = func("init", 0, 2, code),
        "view" => b.0.functions[1] = func("view", 0, 2, code),
        "event" => b.0.functions[2] = func("e", 1, 2, code),
        _ => {
            let f = b.function(func("test", 0, 2, code));
            b.0.tests.push(Test {
                name: "test".into(),
                function: f,
            });
        }
    }
    verify(&b.0)
}

#[track_caller]
fn bad(result: Result<(), Invalid>, part: &str) {
    match result {
        Err(Invalid::Code(_, _, what)) => assert!(what.contains(part), "{what}"),
        other => panic!("expected {part:?}: {other:?}"),
    }
}

#[test]
fn indices_and_counts_are_in_range() {
    for op in [
        O::Const(9),
        O::LoadLocal(2),
        O::StoreLocal(2),
        O::LoadState(1),
        O::Jump(99),
        O::JumpIfFalse(99),
        O::Next(99),
        O::Call(9),
        O::Builtin(applang::builtins::Builtin::Len, 2),
        O::Host(applang::builtins::HostCall::Ask, 0),
    ] {
        // Also where the instruction is never reached.
        bad(with("event", vec![O::None, O::Return, op]), "out of range");
    }
}

#[test]
fn the_stack_is_the_same_on_every_way() {
    bad(with("event", vec![O::Pop]), "empty");
    bad(with("event", vec![O::Int(1), O::Add]), "empty");
    // A loop that leaves a value behind each time.
    bad(with("event", vec![O::Int(1), O::Jump(0)]), "differ");
    bad(
        with("event", vec![O::True, O::JumpIfFalse(3), O::Int(1)]),
        "differ",
    );
    // `a or b`: the jump goes past `b`, with `a` left in its place.
    let or = |to| vec![O::True, O::JumpIfTrueKeep(to), O::Int(1), O::Pop];
    assert_eq!(with("event", or(3)), Ok(()));
    bad(with("event", or(4)), "differ");
}

#[test]
fn iterators_are_only_iterated() {
    let each = |body: Vec<Op>| {
        let mut code = vec![O::List(0), O::Iterate, O::Next(0)];
        code.extend(body);
        code.push(O::Jump(2));
        code[2] = O::Next(code.len() as u16);
        with("event", code)
    };
    assert_eq!(each(vec![O::Pop]), Ok(()));
    // `break` and `return` inside the loop.
    assert_eq!(each(vec![O::Pop, O::Pop, O::Jump(7)]), Ok(()));
    assert_eq!(each(vec![O::Return]), Ok(()));
    bad(each(vec![O::Pop, O::Dup]), "iterator");
    bad(each(vec![O::Pop, O::StoreLocal(0)]), "iterator");
    bad(with("event", vec![O::List(0), O::Next(0)]), "iterator");
    bad(
        with("event", vec![O::List(0), O::Iterate, O::Not]),
        "iterator",
    );
    // An iterator on one way and a value on the other.
    bad(
        with(
            "event",
            vec![
                O::True,
                O::JumpIfFalse(5),
                O::List(0),
                O::Iterate,
                O::Jump(6),
                O::Int(1),
                O::Pop,
            ],
        ),
        "iterators differ",
    );
}

#[test]
fn code_does_not_run_off_its_end() {
    let mut b = Build::new();
    b.0.functions[0].code = vec![O::None];
    b.0.functions[0].lines = vec![1];
    bad(verify(&b.0), "past its end");
    b.0.functions[0].code.clear();
    b.0.functions[0].lines.clear();
    bad(verify(&b.0), "past its end");
}

#[test]
fn the_declared_stack_is_enough() {
    let mut b = Build::new();
    b.0.functions[0].code = vec![O::None, O::None, O::Return];
    b.0.functions[0].lines = vec![1; 3];
    b.0.functions[0].stack = 2;
    assert_eq!(verify(&b.0), Ok(()));
    b.0.functions[0].stack = 1;
    bad(verify(&b.0), "deeper");
    b.0.functions[0].stack = 257;
    assert_eq!(verify(&b.0), Err(Invalid::TooLarge("stack")));
}

#[test]
fn each_part_does_only_what_it_may() {
    let store = vec![O::Int(1), O::StoreState(0)];
    bad(with("view", store.clone()), "may not change");
    assert_eq!(with("event", store.clone()), Ok(()));
    let tap = vec![O::Const(0), O::Tap];
    let enter = vec![O::Int(0), O::Int(1), O::Enter];
    let expect = vec![O::True, O::Expect];
    for code in [tap, enter, expect] {
        assert_eq!(with("test", code.clone()), Ok(()));
        for role in ["init", "view", "event"] {
            bad(with(role, code.clone()), "only a test");
        }
    }
    let gap = vec![O::Widget(Widget::Gap)];
    assert_eq!(with("view", gap.clone()), Ok(()));
    for role in ["init", "event", "test"] {
        bad(with(role, gap.clone()), "only the view");
    }
    // Through calls too.
    let through = |root: &str, code: Vec<Op>| {
        let mut b = Build::new().states(&["s"]);
        let mut body = code;
        body.extend([O::None, O::Return]);
        let inner = b.function(func("inner", 0, 0, body));
        let outer = b.function(func("outer", 0, 0, vec![O::Call(inner), O::Return]));
        let call = vec![O::Call(outer), O::Pop];
        match root {
            "view" => b = b.view(call),
            _ => {
                b.event("e", 0, call);
            }
        }
        verify(&b.0)
    };
    bad(through("view", store), "may not change");
    for call in [
        applang::builtins::HostCall::Ask,
        applang::builtins::HostCall::Fetch,
    ] {
        let ask = vec![O::Const(0), O::Host(call, 1), O::Pop];
        assert_eq!(with("event", ask.clone()), Ok(()));
        for role in ["init", "view"] {
            bad(with(role, ask.clone()), "only an event");
        }
    }
    bad(through("event", gap), "only the view");
}

#[test]
fn widgets_close_and_get_their_arguments() {
    let row = O::Widget(Widget::Row);
    assert_eq!(with("view", vec![row, O::Close]), Ok(()));
    bad(with("view", vec![row]), "left open");
    bad(with("view", vec![O::Close]), "nothing to close");
    bad(
        with("view", vec![O::True, O::JumpIfFalse(3), row]),
        "differ",
    );
    let button = |handler| {
        let w = O::Widget(Widget::Button);
        with("view", vec![O::Const(0), handler, O::None, O::None, w])
    };
    assert_eq!(button(O::Int(0)), Ok(()));
    bad(button(O::Int(1)), "event");
    bad(button(O::None), "event");
    bad(button(O::LoadState(0)), "event");
    let input = |state| with("view", vec![state, O::None, O::Widget(Widget::Input)]);
    assert_eq!(input(O::Int(0)), Ok(()));
    bad(input(O::Int(-1)), "state");
    // A state named before a choice of two is still known after it.
    let slider = vec![
        O::Int(0),
        O::Int(0),
        O::JumpIfTrueKeep(4),
        O::Int(5),
        O::Int(9),
        O::None,
        O::Widget(Widget::Slider),
    ];
    assert_eq!(with("view", slider), Ok(()));
    // One that may be either of two is not.
    let either = vec![
        O::True,
        O::JumpIfTrueKeep(3),
        O::Int(0),
        O::None,
        O::Widget(Widget::Input),
    ];
    bad(with("view", either), "state");
    bad(with("test", vec![O::Int(3), O::Int(1), O::Enter]), "state");
}

#[test]
fn tables_are_checked() {
    let check = |change: fn(&mut Program)| {
        let mut b = Build::new().states(&["s"]);
        b.event("e", 1, vec![]);
        change(&mut b.0);
        verify(&b.0)
    };
    assert_eq!(check(|_| {}), Ok(()));
    let cases: [fn(&mut Program); 10] = [
        |p| p.init = 9,
        |p| p.view = 2,
        |p| p.consts.push(Const::Float(f64::NAN)),
        |p| p.consts.push(Const::Float(f64::INFINITY)),
        |p| p.states.push("s".into()),
        |p| p.name = "n".repeat(257),
        |p| p.events.push(p.events[0].clone()),
        |p| {
            p.events.push(Event {
                name: "f".into(),
                function: 9,
            })
        },
        |p| p.functions[0].lines.clear(),
        |p| p.functions[0].params = 1,
    ];
    for (i, case) in cases.into_iter().enumerate() {
        assert!(check(case).is_err(), "case {i}");
    }
    assert_eq!(
        check(|p| p.consts = vec![Const::Text("x".repeat(60_000)); 5]),
        Err(Invalid::TooLarge("program"))
    );
}

#[test]
fn a_tangled_program_is_checked_in_time() {
    // Deep stacks met again and again from many places.
    let mut code = vec![O::True; 200];
    for i in 0..5000u16 {
        code.extend([O::True, O::JumpIfFalse(200 + 2 * (i % 7))]);
    }
    let start = std::time::Instant::now();
    let _ = with("event", code);
    assert!(start.elapsed().as_secs() < 5);
}

/// One instruction of every kind.
fn every_op() -> Vec<Op> {
    vec![
        O::Const(0),
        O::Int(-5),
        O::None,
        O::True,
        O::False,
        O::LoadLocal(1),
        O::StoreLocal(1),
        O::LoadState(0),
        O::StoreState(0),
        O::Pop,
        O::Dup,
        O::Add,
        O::Sub,
        O::Mul,
        O::Div,
        O::Mod,
        O::Neg,
        O::Not,
        O::Eq,
        O::Ne,
        O::Lt,
        O::Le,
        O::Gt,
        O::Ge,
        O::Jump(1),
        O::JumpIfFalse(2),
        O::JumpIfFalseKeep(3),
        O::JumpIfTrueKeep(4),
        O::List(1),
        O::Map(1),
        O::Index,
        O::SetIndex,
        O::Iterate,
        O::Next(5),
        O::Call(0),
        O::Builtin(applang::builtins::Builtin::Pi, 0),
        O::Host(applang::builtins::HostCall::Now, 0),
        O::Return,
        O::Widget(Widget::Label),
        O::Close,
        O::Tap,
        O::Enter,
        O::Expect,
    ]
}

#[test]
fn bytes_hold_every_instruction_and_table() {
    let mut b = Build::new()
        .uses(&[applang::program::Use::Ai, applang::program::Use::Time])
        .states(&["s", "é"]);
    b.text("héllo");
    b.int(i64::MIN);
    b.float(-0.0);
    b.event("e", 1, vec![]);
    // Unreached, so only their indices and their places are checked.
    let mut code = vec![O::None, O::Return];
    let mut view = code.clone();
    let of_view = |op: &Op| matches!(op, O::Widget(_) | O::Close);
    code.extend(every_op().into_iter().filter(|op| !of_view(op)));
    view.extend(every_op().into_iter().filter(of_view));
    b.0.functions[1] = func("view", 0, 2, view);
    let f = b.function(func("all", 0, 2, code));
    b.0.tests.push(Test {
        name: "a test".into(),
        function: f,
    });
    let program = b.0;
    assert_eq!(verify(&program), Ok(()));
    let bytes = to_bytes(&program);
    assert_eq!(&bytes[..4], b"TAPB");
    let back = from_bytes(&bytes).unwrap();
    assert_eq!(back, program);
    assert_eq!(to_bytes(&back), bytes);
}

#[test]
fn bytes_are_read_strictly() {
    let bytes = to_bytes(&Build::new().0);
    assert!(from_bytes(&bytes).is_ok());
    for end in 0..bytes.len() {
        assert!(from_bytes(&bytes[..end]).is_err());
    }
    let mut more = bytes.clone();
    more.push(0);
    assert_eq!(from_bytes(&more), Err(Invalid::Damaged));
    let mut other = bytes.clone();
    other[4] = BYTECODE_VERSION as u8 + 1;
    assert_eq!(
        from_bytes(&other),
        Err(Invalid::Version(BYTECODE_VERSION + 1))
    );
    assert_eq!(
        from_bytes(&vec![0; MAX_PROGRAM_BYTES + 1]),
        Err(Invalid::TooLarge("program"))
    );
    // A checksum of CRC-32, as others compute it.
    let mut crc = !0u32;
    for &byte in bytes[..10].iter().chain(&bytes[14..]) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 & (crc & 1).wrapping_neg());
        }
    }
    assert_eq!(bytes[10..14], (!crc).to_le_bytes());
}

/// Each entry knows one value less than the one before, so that the long body
/// has to be checked again for each.
fn revisited(depth: usize, body: usize) -> Vec<Op> {
    let entry = |i: usize| depth + (0..i).map(|k| 2 * k + 3).sum::<usize>();
    let start = entry(depth);
    let mut code = vec![O::Int(1); depth];
    for i in 0..depth {
        code.extend(vec![O::Pop; i]);
        code.extend(vec![O::True; i]);
        let next = if i + 1 < depth { entry(i + 1) } else { start };
        code.extend([O::True, O::JumpIfFalse(next as u16), O::Jump(start as u16)]);
    }
    assert_eq!(code.len(), start);
    for _ in 0..body {
        code.extend([O::Dup, O::Pop]);
    }
    code.extend(vec![O::Pop; depth]);
    code.extend([O::None, O::Return]);
    code
}

#[test]
fn checking_takes_bounded_memory() {
    let check = |depth, body| {
        let mut b = Build::new();
        b.0.functions[0] = func("init", 0, 0, revisited(depth, body));
        b.0.functions[0].stack = 200;
        verify(&b.0)
    };
    assert_eq!(check(20, 1_000), Ok(()));
    bad(check(74, 5_300), "too tangled");
}
