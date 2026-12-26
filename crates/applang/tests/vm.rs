mod vm_support;

use std::rc::Rc;

use applang::builtins::{Builtin, HostCall, BUILTINS};
use applang::program::{Op, Use};
use applang::vm::{Entry, Fault, Limits, Node, Run, Vm};
use applang::Value;
use vm_support::*;

fn int(n: i64) -> Value {
    Value::Int(n)
}
fn text(t: &str) -> Value {
    Value::text(t)
}
fn list(items: &[i64]) -> Value {
    Value::list(items.iter().map(|&n| int(n)).collect())
}

/// A constant for a value, or the instructions that make a list.
fn push(b: &mut Build, value: &Value) -> Vec<Op> {
    match value {
        Value::None => vec![O::None],
        Value::Bool(true) => vec![O::True],
        Value::Bool(false) => vec![O::False],
        Value::Int(n) => vec![b.int(*n)],
        Value::Float(f) => vec![b.float(*f)],
        Value::Text(t) => vec![b.text(t)],
        Value::List(items) => {
            let mut code: Vec<Op> = items.iter().flat_map(|v| push(b, v)).collect();
            code.push(O::List(items.len() as u16));
            code
        }
        Value::Map(entries) => {
            let mut code = Vec::new();
            for (k, v) in entries.iter() {
                code.push(b.text(k));
                code.extend(push(b, v));
            }
            code.push(O::Map(entries.len() as u16));
            code
        }
    }
}

fn map(entries: &[(&str, Value)]) -> Value {
    Value::Map(Rc::new(
        entries
            .iter()
            .map(|(k, v)| (Rc::from(*k), v.clone()))
            .collect(),
    ))
}

fn apply(args: &[Value], op: Op) -> Result<Value, Fault> {
    let mut b = Build::new();
    let mut code: Vec<Op> = args.iter().flat_map(|a| push(&mut b, a)).collect();
    code.push(op);
    eval(b, code)
}

fn call(name: &str, args: &[Value]) -> Result<Value, Fault> {
    let builtin = BUILTINS.iter().find(|b| b.0 == name).unwrap().1;
    apply(args, O::Builtin(builtin, args.len() as u8))
}

fn type_fault(result: Result<Value, Fault>, part: &str) {
    match result {
        Err(Fault::Type(message)) => assert!(message.contains(part), "{message}"),
        other => panic!("expected a type fault with {part:?}: {other:?}"),
    }
}

#[test]
fn values_on_the_stack() {
    for v in [Value::None, Value::Bool(true), Value::Bool(false), int(5)] {
        assert_eq!(apply(std::slice::from_ref(&v), O::Dup), Ok(v));
    }
    assert_eq!(eval(Build::new(), vec![O::Int(-4)]), Ok(int(-4)));
    assert_eq!(
        eval(Build::new(), vec![O::Int(1), O::Int(2), O::Pop]),
        Ok(int(1))
    );
    assert_eq!(
        eval(
            Build::new(),
            vec![O::Int(3), O::StoreLocal(2), O::LoadLocal(2)]
        ),
        Ok(int(3))
    );
    assert_eq!(
        eval(
            Build::new(),
            vec![O::Int(3), O::StoreState(0), O::LoadState(0)]
        ),
        Ok(int(3))
    );
    // A local never set is none.
    assert_eq!(eval(Build::new(), vec![O::LoadLocal(1)]), Ok(Value::None));
}

#[test]
fn arithmetic_and_comparison() {
    let f = Value::Float;
    assert_eq!(apply(&[int(2), int(3)], O::Add), Ok(int(5)));
    assert_eq!(apply(&[int(2), f(0.5)], O::Add), Ok(f(2.5)));
    assert_eq!(apply(&[int(2), int(3)], O::Sub), Ok(int(-1)));
    assert_eq!(apply(&[int(4), int(3)], O::Mul), Ok(int(12)));
    assert_eq!(apply(&[int(8), int(2)], O::Div), Ok(int(4)));
    assert_eq!(apply(&[int(7), int(2)], O::Div), Ok(f(3.5)));
    assert_eq!(apply(&[int(7), int(3)], O::Mod), Ok(int(1)));
    assert_eq!(apply(&[int(1), int(0)], O::Div), Err(Fault::DivideByZero));
    assert_eq!(apply(&[f(1.0), int(0)], O::Mod), Err(Fault::DivideByZero));
    assert_eq!(
        apply(&[int(i64::MAX), int(1)], O::Add),
        Err(Fault::Overflow)
    );
    assert_eq!(apply(&[int(i64::MIN)], O::Neg), Err(Fault::Overflow));
    assert_eq!(apply(&[int(5)], O::Neg), Ok(int(-5)));
    type_fault(apply(&[f(1e308), f(10.0)], O::Mul), "too large");
    type_fault(
        apply(&[text("a"), int(1)], O::Add),
        "cannot add text and number; use str(...)",
    );
    type_fault(apply(&[list(&[]), int(1)], O::Sub), "cannot subtract");
    assert_eq!(apply(&[text("ab"), text("c")], O::Add), Ok(text("abc")));
    assert_eq!(apply(&[list(&[1]), list(&[2])], O::Add), Ok(list(&[1, 2])));
    for (value, truth) in [(int(0), true), (text(""), true), (list(&[1]), false)] {
        assert_eq!(apply(&[value], O::Not), Ok(Value::Bool(truth)));
    }
    let t = Value::Bool(true);
    let n = Value::Bool(false);
    assert_eq!(apply(&[int(1), f(1.0)], O::Eq), Ok(t.clone()));
    assert_eq!(apply(&[int(1), int(1)], O::Ne), Ok(n.clone()));
    assert_eq!(apply(&[int(1), Value::Bool(true)], O::Eq), Ok(n.clone()));
    assert_eq!(apply(&[list(&[1]), list(&[1])], O::Eq), Ok(t.clone()));
    let a = map(&[("x", int(1)), ("y", int(2))]);
    let b = map(&[("y", int(2)), ("x", int(1))]);
    assert_eq!(apply(&[a, b], O::Eq), Ok(t.clone()));
    assert_eq!(apply(&[int(1), int(2)], O::Lt), Ok(t.clone()));
    assert_eq!(apply(&[int(2), int(2)], O::Le), Ok(t.clone()));
    assert_eq!(apply(&[text("b"), text("a")], O::Gt), Ok(t.clone()));
    assert_eq!(apply(&[int(1), int(2)], O::Ge), Ok(n.clone()));
    // Exact where a fraction cannot hold the whole number.
    assert_eq!(
        apply(&[int((1 << 53) + 1), f(9_007_199_254_740_992.0)], O::Gt),
        Ok(t)
    );
    type_fault(apply(&[int(1), text("1")], O::Lt), "cannot compare");
}

#[test]
fn jumps_and_loops() {
    // while i < 5: i = i + 1
    let code = vec![
        O::Int(0),
        O::StoreLocal(0),
        O::LoadLocal(0),
        O::Int(5),
        O::Lt,
        O::JumpIfFalse(11),
        O::LoadLocal(0),
        O::Int(1),
        O::Add,
        O::StoreLocal(0),
        O::Jump(2),
        O::LoadLocal(0),
    ];
    assert_eq!(eval(Build::new(), code), Ok(int(5)));
    // `a or b`, `a and b`
    let or = |a| vec![O::Int(a), O::JumpIfTrueKeep(3), O::Int(9)];
    let and = |a| vec![O::Int(a), O::JumpIfFalseKeep(3), O::Int(9)];
    assert_eq!(eval(Build::new(), or(1)), Ok(int(1)));
    assert_eq!(eval(Build::new(), or(0)), Ok(int(9)));
    assert_eq!(eval(Build::new(), and(1)), Ok(int(9)));
    assert_eq!(eval(Build::new(), and(0)), Ok(int(0)));
}

/// `sum = ""; for x in source: sum = sum + str(x)`
fn joined(source: Value) -> Result<Value, Fault> {
    let mut b = Build::new();
    let empty = b.text("");
    let mut code = vec![empty, O::StoreLocal(0)];
    code.extend(push(&mut b, &source));
    code.push(O::Iterate);
    let top = code.len() as u16;
    code.extend([
        O::Next(top + 7),
        O::StoreLocal(1),
        O::LoadLocal(0),
        O::LoadLocal(1),
        O::Builtin(Builtin::Str, 1),
        O::Add,
        O::StoreLocal(0),
    ]);
    code.insert(top as usize + 7, O::Jump(top));
    code[top as usize] = O::Next(top + 8);
    code.push(O::LoadLocal(0));
    eval(b, code)
}

#[test]
fn for_goes_through_lists_texts_and_maps() {
    assert_eq!(joined(list(&[1, 2, 3])), Ok(text("123")));
    assert_eq!(joined(list(&[])), Ok(text("")));
    assert_eq!(joined(text("né!")), Ok(text("né!")));
    assert_eq!(joined(map(&[("b", int(1)), ("a", int(2))])), Ok(text("ba")));
    type_fault(joined(int(3)), "range");
}

#[test]
fn lists_maps_and_places() {
    assert_eq!(apply(&[int(1), int(2)], O::List(2)), Ok(list(&[1, 2])));
    assert_eq!(
        apply(&[text("a"), int(1), text("a"), int(2)], O::Map(2)),
        Ok(map(&[("a", int(2))]))
    );
    type_fault(apply(&[int(1), int(1)], O::Map(1)), "must be text");
    assert_eq!(apply(&[list(&[4, 5]), int(-1)], O::Index), Ok(int(5)));
    assert_eq!(apply(&[text("aé"), int(1)], O::Index), Ok(text("é")));
    assert_eq!(
        apply(&[map(&[("k", int(3))]), text("k")], O::Index),
        Ok(int(3))
    );
    for (a, i) in [
        (list(&[1]), int(1)),
        (list(&[1]), int(-2)),
        (text(""), int(0)),
        (map(&[]), text("k")),
    ] {
        assert_eq!(apply(&[a, i], O::Index), Err(Fault::NoSuchItem));
    }
    type_fault(apply(&[int(1), int(0)], O::Index), "has items");
    assert_eq!(
        apply(&[list(&[1, 2]), int(0), int(9)], O::SetIndex),
        Ok(list(&[9, 2]))
    );
    assert_eq!(
        apply(&[map(&[("a", int(1))]), text("b"), int(2)], O::SetIndex),
        Ok(map(&[("a", int(1)), ("b", int(2))]))
    );
    assert_eq!(
        apply(&[list(&[]), int(0), int(9)], O::SetIndex),
        Err(Fault::NoSuchItem)
    );
    type_fault(
        apply(&[text("ab"), int(0), text("c")], O::SetIndex),
        "list or map",
    );
    // A copy is changed, not what else holds the list.
    let mut b = Build::new().states(&["old", "r"]);
    let one = b.int(1);
    let mut vm = b
        .init(vec![
            one,
            O::List(1),
            O::Dup,
            O::StoreState(0),
            O::Int(0),
            O::Int(2),
            O::SetIndex,
            O::StoreState(1),
        ])
        .vm();
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert_eq!(vm.state("old"), Some(&list(&[1])));
    assert_eq!(vm.state("r"), Some(&list(&[2])));
}

#[test]
fn text_functions() {
    let f = Value::Float;
    let shows = [
        (int(-3), "-3"),
        (f(0.1 + 0.2), "0.3"),
        (f(5.0), "5"),
        (f(-0.0), "0"),
        (f(2.5e-3), "0.0025"),
        (f(1.0 / 3.0), "0.333333333333"),
        (f(1e21), "1e21"),
        (f(-1.25e-9), "-1.25e-9"),
        (f(123456.75), "123456.75"),
        (Value::None, "none"),
        (Value::Bool(true), "true"),
        (text("a\"b"), "a\"b"),
        (
            Value::list(vec![int(1), text("a\n"), list(&[])]),
            "[1, \"a\\n\", []]",
        ),
        (map(&[("a", int(1)), ("b", f(2.0))]), "{\"a\": 1, \"b\": 2}"),
    ];
    assert_eq!(int(i64::MIN).show(30), "-9223372036854775808");
    assert_eq!(list(&[0, -10]).show(30), "[0, -10]");
    for (value, want) in shows {
        assert_eq!(value.show(1000), want);
        assert_eq!(call("str", &[value]), Ok(text(want)));
    }
    assert_eq!(list(&[1, 2, 3]).show(5), "[1, 2");
    assert_eq!(text("éé").show(3), "é");
    assert_eq!(call("num", &[text(" 12 ")]), Ok(int(12)));
    assert_eq!(call("num", &[text("-1.5e2")]), Ok(f(-150.0)));
    for bad in ["", "x", "1 2", "inf", "nan", "1e999"] {
        assert_eq!(call("num", &[text(bad)]), Ok(Value::None), "{bad}");
    }
    assert_eq!(call("len", &[text("né")]), Ok(int(2)));
    assert_eq!(call("upper", &[text("straße")]), Ok(text("STRASSE")));
    assert_eq!(call("lower", &[text("AbC")]), Ok(text("abc")));
    assert_eq!(
        call("split", &[text(" a  b ")]),
        Ok(Value::list(vec![text("a"), text("b")]))
    );
    assert_eq!(
        call("split", &[text("a,,b"), text(",")]),
        Ok(Value::list(vec![text("a"), text(""), text("b")]))
    );
    type_fault(call("split", &[text("a"), text("")]), "split");
    let parts = Value::list(vec![text("a"), int(2)]);
    assert_eq!(call("join", std::slice::from_ref(&parts)), Ok(text("a2")));
    assert_eq!(call("join", &[parts, text(", ")]), Ok(text("a, 2")));
    assert_eq!(
        call("replace", &[text("aaa"), text("a"), text("bb")]),
        Ok(text("bbbbbb"))
    );
    type_fault(
        call("replace", &[text("a"), text(""), text("b")]),
        "replace",
    );
    assert_eq!(
        call("slice", &[text("héllo"), int(1), int(3)]),
        Ok(text("él"))
    );
    assert_eq!(call("slice", &[text("abc"), int(-2)]), Ok(text("bc")));
    assert_eq!(
        call("slice", &[list(&[1, 2, 3]), int(1), int(99)]),
        Ok(list(&[2, 3]))
    );
    assert_eq!(
        call("slice", &[list(&[1, 2]), int(2), int(0)]),
        Ok(list(&[]))
    );
}

#[test]
fn list_and_number_functions() {
    let f = Value::Float;
    assert_eq!(call("len", &[list(&[1, 2])]), Ok(int(2)));
    assert_eq!(call("append", &[list(&[1]), int(2)]), Ok(list(&[1, 2])));
    assert_eq!(
        call("remove", &[list(&[1, 2, 3]), int(-2)]),
        Ok(list(&[1, 3]))
    );
    assert_eq!(
        call("remove", &[map(&[("a", int(1))]), text("a")]),
        Ok(map(&[]))
    );
    assert_eq!(
        call("remove", &[map(&[]), text("a")]),
        Err(Fault::NoSuchItem)
    );
    assert_eq!(
        call("keys", &[map(&[("z", int(1)), ("a", int(2))])]),
        Ok(Value::list(vec![text("z"), text("a")]))
    );
    let yes = Ok(Value::Bool(true));
    assert_eq!(call("has", &[list(&[1, 2]), f(2.0)]), yes);
    assert_eq!(call("has", &[map(&[("k", int(0))]), text("k")]), yes);
    assert_eq!(call("has", &[text("hello"), text("ll")]), yes);
    assert_eq!(call("has", &[list(&[]), int(1)]), Ok(Value::Bool(false)));
    assert_eq!(call("abs", &[int(-2)]), Ok(int(2)));
    assert_eq!(call("abs", &[f(-2.5)]), Ok(f(2.5)));
    assert_eq!(call("min", &[int(2), f(1.5)]), Ok(f(1.5)));
    assert_eq!(call("max", &[text("a"), text("b")]), Ok(text("b")));
    assert_eq!(call("round", &[f(2.5)]), Ok(int(3)));
    assert_eq!(call("round", &[f(-2.5)]), Ok(int(-3)));
    assert_eq!(call("round", &[f(2.345), int(1)]), Ok(f(2.3)));
    assert_eq!(call("round", &[int(1250), int(-2)]), Ok(int(1300)));
    assert_eq!(call("floor", &[f(-1.5)]), Ok(int(-2)));
    assert_eq!(call("floor", &[f(1e300)]), Err(Fault::Overflow));
    assert_eq!(call("sqrt", &[int(9)]), Ok(f(3.0)));
    type_fault(call("sqrt", &[int(-1)]), "negative");
    assert_eq!(call("pow", &[int(2), int(10)]), Ok(int(1024)));
    assert_eq!(call("pow", &[int(3), int(64)]), Err(Fault::Overflow));
    assert_eq!(call("pow", &[int(4), f(0.5)]), Ok(f(2.0)));
    type_fault(call("pow", &[int(-4), f(0.5)]), "negative");
    assert_eq!(call("sin", &[int(0)]), Ok(f(0.0)));
    assert_eq!(call("cos", &[int(0)]), Ok(f(1.0)));
    assert_eq!(call("tan", &[int(0)]), Ok(f(0.0)));
    assert_eq!(call("log", &[int(1)]), Ok(f(0.0)));
    assert_eq!(call("exp", &[int(0)]), Ok(f(1.0)));
    type_fault(call("log", &[int(0)]), "above zero");
    type_fault(call("exp", &[int(1000)]), "too large");
    type_fault(call("sin", &[text("1")]), "number");
    assert_eq!(call("sum", &[list(&[1, 2, 3])]), Ok(int(6)));
    assert_eq!(call("sum", &[list(&[])]), Ok(int(0)));
    assert_eq!(call("sort", &[list(&[3, 1, 2])]), Ok(list(&[1, 2, 3])));
    assert_eq!(
        call("sort", &[Value::list(vec![text("b"), text("a")])]),
        Ok(Value::list(vec![text("a"), text("b")]))
    );
    type_fault(
        call("sort", &[Value::list(vec![int(1), text("a")])]),
        "only numbers",
    );
    assert_eq!(call("range", &[int(3)]), Ok(list(&[0, 1, 2])));
    assert_eq!(call("range", &[int(2), int(4)]), Ok(list(&[2, 3])));
    assert_eq!(call("range", &[int(4), int(2)]), Ok(list(&[])));
    assert_eq!(
        call("range", &[int(i64::MIN), int(i64::MAX)]),
        Err(Fault::OutOfMemory)
    );
    assert_eq!(call("pi", &[]), Ok(f(std::f64::consts::PI)));
}

#[test]
fn calc() {
    let calc = |source: &str| call("calc", &[text(source)]).unwrap();
    let f = Value::Float;
    for (source, want) in [
        ("2+3*4", int(14)),
        ("(2+3)*4", int(20)),
        ("7/2", f(3.5)),
        ("8 / 4", int(2)),
        ("10 % 3", int(1)),
        ("2^3^2", int(512)),
        ("-2^2", int(-4)),
        ("(-2)^2", int(4)),
        ("2^-1", f(0.5)),
        ("--3", int(3)),
        ("1.5+.5", f(2.0)),
        ("6×7", int(42)),
        ("9÷3", int(3)),
        ("5−8", int(-3)),
        ("√9+1", f(4.0)),
        ("√(16)*2", f(8.0)),
        ("sqrt(4)^2", f(4.0)),
        ("log(1000)", f(3.0)),
        ("ln(1)", f(0.0)),
        ("cos(0)+sin(0)+tan(0)+exp(0)", f(2.0)),
        ("2*pi", f(std::f64::consts::TAU)),
        ("9223372036854775807-1", int(i64::MAX - 1)),
    ] {
        assert_eq!(calc(source), want, "{source}");
    }
    for bad in [
        "",
        "2+",
        "*2",
        "1/0",
        "(1",
        "1)",
        "2 3",
        "sqrt 4",
        "sqrt(-1)",
        "√-4",
        "abc",
        "1..2",
        "9223372036854775807+1",
        "10^1000000",
        "2(3)",
    ] {
        assert_eq!(calc(bad), text("error"), "{bad}");
    }
    // Neither deep nor long input goes anywhere bad.
    let deep = format!("{}1{}", "(".repeat(2000), ")".repeat(2000));
    assert_eq!(calc(&deep), int(1));
    assert_eq!(calc(&"-".repeat(5000)), text("error"));
}

#[test]
fn calls_returns_and_events() {
    let mut b = Build::new().states(&["r"]);
    // fn sub(a, b): return a - b
    let sub = b.function(func(
        "sub",
        2,
        2,
        vec![O::LoadLocal(0), O::LoadLocal(1), O::Sub, O::Return],
    ));
    let set = b.event(
        "set",
        1,
        vec![O::LoadLocal(0), O::Int(1), O::Call(sub), O::StoreState(0)],
    );
    let none = b.event("none", 0, vec![O::Int(8), O::StoreState(0)]);
    let two = b.event("two", 2, vec![O::LoadLocal(1), O::StoreState(0)]);
    let mut vm = b.vm();
    let mut host = TestHost::default();
    vm.start(Entry::Event(set), int(10));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    assert_eq!(vm.state("r"), Some(&int(9)));
    vm.start(Entry::Event(none), int(10));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    assert_eq!(vm.state("r"), Some(&int(8)));
    vm.start(Entry::Event(two), int(10));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    assert_eq!(vm.state("r"), Some(&Value::None));
    assert_eq!(
        trapped(go(&mut vm, Entry::Event(99))).fault,
        Fault::NoSuchItem
    );
    assert_eq!(
        trapped(go(&mut vm, Entry::Test(99))).fault,
        Fault::NoSuchItem
    );
}

#[test]
fn a_trap_or_a_cancel_leaves_the_states() {
    let mut b = Build::new().states(&["n"]);
    let bad = b.event(
        "bad",
        0,
        vec![O::Int(2), O::StoreState(0), O::Int(1), O::Int(0), O::Div],
    );
    let endless = b.event("endless", 0, vec![O::Int(3), O::StoreState(0), O::Jump(2)]);
    let mut vm = b.init(vec![O::Int(1), O::StoreState(0)]).vm();
    assert_eq!(vm.state("n"), Some(&Value::None));
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);

    let trap = trapped(go(&mut vm, Entry::Event(bad)));
    assert_eq!(
        (trap.fault, trap.line, trap.function.as_str()),
        (Fault::DivideByZero, 5, "bad")
    );
    assert_eq!(vm.state("n"), Some(&int(1)));

    let mut host = TestHost::default();
    vm.start(Entry::Event(endless), Value::None);
    assert_eq!(vm.run(100, &mut host), Run::Paused);
    assert_eq!(vm.state("n"), Some(&int(3)));
    assert!(vm.spent() >= 100 && vm.spent() < 110);
    vm.cancel();
    assert_eq!(vm.state("n"), Some(&int(1)));
    assert_eq!(vm.run(100, &mut host), Run::Done);

    // Starting anew abandons what was paused.
    vm.start(Entry::Event(endless), Value::None);
    assert_eq!(vm.run(100, &mut host), Run::Paused);
    assert_eq!(go(&mut vm, Entry::View), Run::Done);
    assert_eq!(vm.state("n"), Some(&int(1)));
}

#[test]
fn endless_loops_and_recursion_end() {
    let mut b = Build::new();
    let spin = b.event("spin", 0, vec![O::Jump(0)]);
    let again = b.function(func("again", 0, 0, vec![O::Int(0), O::Return]));
    b.0.functions[again as usize] = func("again", 0, 0, vec![O::Call(again), O::Return]);
    let recurse = b.event("recurse", 0, vec![O::Call(again)]);
    let mut vm = b.vm();
    let trap = trapped(go(&mut vm, Entry::Event(spin)));
    assert_eq!(trap.fault, Fault::OutOfFuel);
    assert!(vm.spent() <= vm.limits().fuel + 1);
    assert_eq!(
        trapped(go(&mut vm, Entry::Event(recurse))).fault,
        Fault::TooDeep
    );
}

#[test]
fn a_deep_stack_of_calls_is_counted_as_memory() {
    let mut b = Build::new();
    let again = b.function(func("again", 0, 128, vec![O::Int(0), O::Return]));
    b.0.functions[again as usize] = func("again", 0, 128, vec![O::Call(again), O::Return]);
    let recurse = b.event("recurse", 0, vec![O::Call(again)]);
    let mut vm = b.vm_with(Limits {
        calls: usize::MAX,
        memory: 1 << 20,
        ..Limits::default()
    });
    assert_eq!(
        trapped(go(&mut vm, Entry::Event(recurse))).fault,
        Fault::OutOfMemory
    );
    assert!(vm.memory().1 <= 1 << 20);
}

/// `x = [x]` again and again, `n` times.
fn nested(n: i64) -> Result<Value, Fault> {
    let code = vec![
        O::List(0),
        O::StoreLocal(0),
        O::Int(0),
        O::StoreLocal(1),
        O::LoadLocal(1),
        O::Int(n as i32),
        O::Lt,
        O::JumpIfFalse(15),
        O::LoadLocal(0),
        O::List(1),
        O::StoreLocal(0),
        O::LoadLocal(1),
        O::Int(1),
        O::Add,
        O::StoreLocal(1),
        O::LoadLocal(0),
    ];
    let mut code = code;
    code.insert(15, O::Jump(4));
    code[7] = O::JumpIfFalse(16);
    eval(Build::new(), code)
}

#[test]
fn nesting_is_bounded() {
    assert!(nested(31).is_ok());
    assert_eq!(nested(32), Err(Fault::TooDeep));
    assert_eq!(nested(1000), Err(Fault::TooDeep));
}

#[test]
fn values_from_outside_are_checked() {
    let mut deep = Value::list(Vec::new());
    for _ in 0..200_000 {
        deep = Value::list(vec![deep]);
    }
    let mut b = Build::new().states(&["s"]);
    let keep = b.event("keep", 1, vec![O::LoadLocal(0), O::StoreState(0)]);
    let mut vm = b.vm();
    assert!(!vm.set_state(0, deep));
    assert!(!vm.set_state(1, int(1)));
    assert!(!vm.set_state(0, text(&"x".repeat(70_000))));
    assert!(!vm.set_state(0, Value::Float(f64::NAN)));
    assert!(!vm.set_state(0, Value::list(vec![Value::None; 5000])));
    assert!(vm.set_state(0, text("hi")));
    assert_eq!(vm.state("s"), Some(&text("hi")));

    let mut deep = Value::list(Vec::new());
    for _ in 0..100 {
        deep = Value::list(vec![deep]);
    }
    vm.start(Entry::Event(keep), deep);
    let mut host = TestHost::default();
    assert_eq!(trapped(finish(&mut vm, &mut host)).fault, Fault::TooDeep);
    assert_eq!(vm.state("s"), Some(&text("hi")));
}

#[test]
fn host_calls_need_uses_and_permission() {
    let program = |uses: &[Use]| {
        let mut b = Build::new().uses(uses).states(&["s"]);
        let url = b.text("u");
        b.event(
            "go",
            0,
            vec![url, O::Host(HostCall::Fetch, 1), O::StoreState(0)],
        );
        Rc::new(b.0)
    };
    let run = |uses: &[Use], allowed: &[Use], host: &mut TestHost| {
        let mut vm = Vm::new(program(uses), allowed, Limits::default()).unwrap();
        vm.start(Entry::Event(0), Value::None);
        let run = finish(&mut vm, host);
        (run, vm.state("s").unwrap().clone())
    };
    let mut host = TestHost::default();
    for (uses, allowed, part) in [
        (
            &[][..],
            &[Use::Network][..],
            "needs the line `uses network`",
        ),
        (&[Use::Network][..], &[Use::Ai][..], "`uses network` is not"),
    ] {
        match trapped(run(uses, allowed, &mut host).0).fault {
            Fault::Host(message) => assert!(message.contains(part), "{message}"),
            other => panic!("{other:?}"),
        }
    }
    assert!(host.calls.is_empty());
    let both = &[Use::Network][..];
    assert_eq!(run(both, both, &mut host), (Run::Done, int(7)));
    assert_eq!(host.calls, vec![(HostCall::Fetch, vec![text("u")])]);

    host.answer = Some(Err("é".repeat(500)));
    match trapped(run(both, both, &mut host).0).fault {
        Fault::Host(message) => assert_eq!(message.len(), 200),
        other => panic!("{other:?}"),
    }
    host.answer = Some(Ok(text(&"x".repeat(100_000))));
    assert_eq!(
        trapped(run(both, both, &mut host).0).fault,
        Fault::OutOfMemory
    );
    host.answer = Some(Ok(Value::Float(f64::INFINITY)));
    assert!(matches!(
        trapped(run(both, both, &mut host).0).fault,
        Fault::Type(_)
    ));
}

/// The view of a small app with every widget.
fn all_widgets(b: &mut Build) -> Vec<Op> {
    let s = |b: &mut Build, t: &str| b.text(t);
    let (hi, large, ok, words, cur) = (
        s(b, "hi"),
        s(b, "large"),
        s(b, "ok"),
        s(b, "a b"),
        s(b, "accent"),
    );
    let w = O::Widget;
    let n = O::Int;
    let mut code = vec![
        hi,
        large,
        cur,
        w(W::Text),
        hi,
        w(W::Title),
        ok,
        n(0),
        O::None,
        O::None,
        w(W::Button),
        words,
        n(0),
        O::None,
        O::None,
        w(W::Buttons),
        n(0),
        O::None,
        w(W::Input),
        n(1),
        n(0),
        n(10),
        n(2),
        w(W::Slider),
        n(2),
        hi,
        w(W::Toggle),
        O::List(0),
        O::None,
        w(W::List),
        O::List(0),
        w(W::Table),
        n(1),
        w(W::Progress),
        O::List(0),
        O::None,
        w(W::Chart),
        w(W::Gap),
    ];
    for widget in [W::Row, W::Column, W::Scroll] {
        code.extend([w(widget), O::Close]);
    }
    code.extend([
        n(2),
        w(W::Grid),
        O::None,
        w(W::Card),
        O::True,
        O::None,
        w(W::Dialog),
        O::Close,
        O::Close,
        O::Close,
        n(100),
        w(W::Canvas),
        n(0),
        n(0),
        n(1),
        n(1),
        O::None,
        w(W::Line),
        n(0),
        n(0),
        n(1),
        n(1),
        O::None,
        w(W::Rect),
        n(0),
        n(0),
        n(1),
        O::None,
        w(W::Circle),
        n(0),
        n(0),
        hi,
        O::None,
        w(W::Label),
        O::Close,
    ]);
    code
}

fn count(nodes: &[Node]) -> usize {
    nodes.iter().map(|n| 1 + count(&n.children)).sum()
}

#[test]
fn every_widget_makes_a_node() {
    let mut b = Build::new().states(&["a", "b", "c"]);
    b.event("press", 1, vec![]);
    let code = all_widgets(&mut b);
    let mut vm = b.view(code).vm();
    assert_eq!(go(&mut vm, Entry::View), Run::Done);
    let view = vm.view();
    assert_eq!(count(view), 23);
    assert_eq!(view[0].widget, W::Text);
    assert_eq!(
        view[0].args,
        vec![text("hi"), text("large"), text("accent")]
    );
    assert_eq!(view[0].line, 4);
    let grid = view.iter().find(|n| n.widget == W::Grid).unwrap();
    assert_eq!(grid.children[0].children[0].widget, W::Dialog);
    let canvas = view.last().unwrap();
    assert_eq!((canvas.widget, canvas.children.len()), (W::Canvas, 4));
}

fn view_fault(code: Vec<Op>, limits: Limits) -> Fault {
    let mut vm = Build::new().view(code).vm_with(limits);
    let fault = trapped(go(&mut vm, Entry::View)).fault;
    assert!(vm.view().is_empty());
    fault
}

#[test]
fn widgets_are_bounded_and_checked() {
    let limits = Limits::default();
    // Gaps without end.
    let bomb = vec![O::Widget(W::Gap), O::Jump(0)];
    assert_eq!(view_fault(bomb, limits), Fault::TooManyWidgets);
    // A view that calls itself inside a row.
    let deep = vec![O::Widget(W::Row), O::Call(1), O::Pop, O::Close];
    assert_eq!(view_fault(deep.clone(), limits), Fault::TooManyWidgets);
    let free = Limits {
        depth: usize::MAX,
        calls: usize::MAX,
        widgets: usize::MAX,
        ..limits
    };
    assert_eq!(view_fault(deep, free), Fault::TooManyWidgets);
    let shape = vec![
        O::Int(0),
        O::Int(0),
        O::Int(1),
        O::None,
        O::Widget(W::Circle),
    ];
    assert!(matches!(view_fault(shape, limits), Fault::Type(_)));
    let in_canvas = vec![O::Int(1), O::Widget(W::Canvas), O::Widget(W::Gap), O::Close];
    assert!(matches!(view_fault(in_canvas, limits), Fault::Type(_)));
    for code in [
        vec![O::Int(1), O::Widget(W::Table)],
        vec![O::True, O::Widget(W::Progress)],
        vec![O::Int(0), O::Widget(W::Grid), O::Close],
        vec![O::Int(1), O::Int(5), O::None, O::Widget(W::Text)],
    ] {
        assert!(matches!(view_fault(code, limits), Fault::Type(_)));
    }
}

/// A counter with a button, a keypad, a list and the bound widgets.
fn app() -> Build {
    let mut b = Build::new().states(&["n", "name", "level", "on", "items", "key"]);
    let press = b.event("press", 1, vec![O::LoadLocal(0), O::StoreState(5)]);
    let add = b.event(
        "add",
        0,
        vec![O::LoadState(0), O::Int(1), O::Add, O::StoreState(0)],
    );
    let (plus, keys, hidden) = (b.text("+"), b.text("7 8"), b.text("hidden"));
    let (x, empty, label) = (b.text("x"), b.text(""), b.text("on"));
    let view = vec![
        plus,
        O::Int(i32::from(add)),
        O::None,
        O::None,
        O::Widget(W::Button),
        keys,
        O::Int(i32::from(press)),
        O::None,
        O::None,
        O::Widget(W::Buttons),
        O::False,
        O::None,
        O::Widget(W::Dialog),
        hidden,
        O::Int(i32::from(add)),
        O::None,
        O::None,
        O::Widget(W::Button),
        O::Close,
        O::LoadState(4),
        O::Int(i32::from(press)),
        O::Widget(W::List),
        O::Int(1),
        O::None,
        O::Widget(W::Input),
        O::Int(2),
        O::Int(0),
        O::Int(10),
        O::Int(2),
        O::Widget(W::Slider),
        O::Int(3),
        label,
        O::Widget(W::Toggle),
    ];
    b.view(view).init(vec![
        O::Int(0),
        O::StoreState(0),
        empty,
        O::StoreState(1),
        x,
        O::List(1),
        O::StoreState(4),
    ])
}

#[test]
fn tests_tap_enter_and_expect() {
    let mut b = app();
    let (plus, seven, x) = (b.text("+"), b.text("7"), b.text("x"));
    let ada = b.text("Ada");
    let expect = |code: &mut Vec<Op>, state: u8, want: Op| {
        code.extend([O::LoadState(state), want, O::Eq, O::Expect]);
    };
    let mut code = vec![plus, O::Tap, plus, O::Tap];
    expect(&mut code, 0, O::Int(2));
    code.extend([seven, O::Tap]);
    expect(&mut code, 5, seven);
    code.extend([x, O::Tap]);
    expect(&mut code, 5, x);
    code.extend([O::Int(1), ada, O::Enter]);
    expect(&mut code, 1, ada);
    code.extend([O::Int(2), O::Int(99), O::Enter]);
    expect(&mut code, 2, O::Int(10));
    code.extend([O::Int(2), O::Int(3), O::Enter]);
    expect(&mut code, 2, O::Int(4));
    code.extend([O::Int(3), O::Int(1), O::Enter]);
    expect(&mut code, 3, O::True);
    let good = b.test("good", code);
    let wrong = b.test("wrong", vec![plus, O::Tap, O::False, O::Expect]);
    let hidden = b.text("hidden");
    let missing = b.test("missing", vec![hidden, O::Tap]);
    let unbound = b.test("unbound", vec![O::Int(0), O::Int(1), O::Enter]);
    let slide = b.test("slide", vec![O::Int(2), ada, O::Enter]);
    let mut vm = b.vm();
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert!(vm.set_state(0, int(40)));
    assert_eq!(go(&mut vm, Entry::View), Run::Done);
    let before = vm.view().to_vec();

    assert_eq!(go(&mut vm, Entry::Test(good)), Run::Done);
    assert_eq!(vm.state("n"), Some(&int(40)));
    assert_eq!(vm.view(), before);
    let trap = trapped(go(&mut vm, Entry::Test(wrong)));
    assert_eq!((trap.fault, trap.line), (Fault::NotAsExpected, 4));
    assert_eq!(vm.state("n"), Some(&int(40)));
    match trapped(go(&mut vm, Entry::Test(missing))).fault {
        Fault::Type(message) => assert_eq!(
            message,
            "tap: there is no button \"hidden\"; the buttons are: \"+\", \"7\", \"8\", \"x\""
        ),
        other => panic!("{other:?}"),
    }
    for entry in [unbound, slide] {
        assert!(matches!(
            trapped(go(&mut vm, Entry::Test(entry))).fault,
            Fault::Type(_)
        ));
    }
    assert_eq!(vm.state("n"), Some(&int(40)));

    // What the user enters while a test is paused is for the app.
    let mut host = TestHost::default();
    vm.start(Entry::Test(good), Value::None);
    assert_eq!(vm.run(10, &mut host), Run::Paused);
    assert!(vm.set_state(0, int(50)));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    assert_eq!(vm.state("n"), Some(&int(50)));
}

#[test]
fn a_view_run_by_a_test_uses_its_fuel() {
    let mut b = app();
    let plus = b.text("+");
    let test = b.test("t", vec![plus, O::Tap]);
    let mut vm = b.vm();
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert_eq!(go(&mut vm, Entry::View), Run::Done);
    let view = vm.spent();
    assert_eq!(go(&mut vm, Entry::Test(test)), Run::Done);
    assert!(vm.spent() > view);
}

#[test]
fn two_machines_do_not_touch_each_other() {
    let build = || {
        let mut b = Build::new().states(&["n"]);
        b.event(
            "add",
            0,
            vec![O::LoadState(0), O::Int(1), O::Add, O::StoreState(0)],
        );
        b.init(vec![O::Int(0), O::StoreState(0)])
    };
    let program = Rc::new(build().0);
    let new = || Vm::new(program.clone(), &[], Limits::default()).unwrap();
    let (mut a, mut b) = (new(), new());
    let mut host = TestHost::default();
    assert_eq!(go(&mut a, Entry::Init), Run::Done);
    assert_eq!(go(&mut b, Entry::Init), Run::Done);
    a.start(Entry::Event(0), Value::None);
    assert_eq!(a.run(1, &mut host), Run::Paused);
    for _ in 0..3 {
        assert_eq!(go(&mut b, Entry::Event(0)), Run::Done);
    }
    assert_eq!(finish(&mut a, &mut host), Run::Done);
    assert_eq!(a.state("n"), Some(&int(1)));
    assert_eq!(b.state("n"), Some(&int(3)));
}

/// Shows its rate with `cargo test --release -p applang --test vm speed -- --nocapture`.
#[test]
fn speed() {
    let mut b = Build::new();
    let spin = b.event("spin", 0, vec![]);
    b.0.functions[2] = func(
        "spin",
        0,
        1,
        vec![
            O::Int(0),
            O::StoreLocal(0),
            O::LoadLocal(0),
            O::Int(1),
            O::Add,
            O::StoreLocal(0),
            O::Jump(2),
        ],
    );
    let fuel = 5_000_000;
    let mut vm = b.vm_with(Limits {
        fuel,
        ..Limits::default()
    });
    let start = std::time::Instant::now();
    assert_eq!(
        trapped(go(&mut vm, Entry::Event(spin))).fault,
        Fault::OutOfFuel
    );
    println!(
        "{:.0} million instructions a second",
        fuel as f64 / 1e6 / start.elapsed().as_secs_f64()
    );
}

fn compiled(source: &str, limits: Limits) -> Vm {
    let program = applang::compile(source).unwrap_or_else(|d| panic!("{d:?}\n{source}"));
    Vm::new(Rc::new(program), &[], limits).unwrap()
}

/// `go` reads `name`, takes a while, then stores over it.
const SLOW: &str = "app \"a\"\nstate name = \"old\"\nstate seen = \"\"\nstate end = 0\n\
    view:\n    button(\"g\", go)\n    button(\"b\", bad)\n\
    on go():\n    first = name\n    for i in range(100):\n        pass\n    seen = first + name\n    name = \"\"\n\
    on bad():\n    for i in range(100):\n        pass\n    name = \"\"\n    end = 1 / 0\n";

#[test]
fn what_is_entered_while_a_handler_is_paused_is_not_lost() {
    let mut host = TestHost::default();
    let mut vm = compiled(SLOW, Limits::default());
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);

    vm.start(Entry::Event(0), Value::None);
    assert_eq!(vm.run(50, &mut host), Run::Paused);
    assert!(vm.set_state(0, text("typ")));
    assert!(vm.set_state(0, text("typed")));
    assert_eq!(vm.state("name"), Some(&text("typed")));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    // The handler went on with what it began with; the entry came after it.
    assert_eq!(vm.state("seen"), Some(&text("oldold")));
    assert_eq!(vm.state("name"), Some(&text("typed")));
    // The next event is not overwritten.
    assert_eq!(go(&mut vm, Entry::Event(0)), Run::Done);
    assert_eq!(vm.state("name"), Some(&text("")));

    for trap in [true, false] {
        vm.start(Entry::Event(1), Value::None);
        assert_eq!(vm.run(50, &mut host), Run::Paused);
        let entered = text(if trap { "one" } else { "two" });
        assert!(vm.set_state(0, entered.clone()));
        if trap {
            assert!(matches!(finish(&mut vm, &mut host), Run::Trapped(_)));
        } else {
            vm.cancel();
        }
        assert_eq!(vm.state("name"), Some(&entered));
        assert_eq!(vm.state("end"), Some(&int(0)));
    }

    // A restored state outlasts the init it arrives during.
    vm.start(Entry::Init, Value::None);
    assert_eq!(vm.run(1, &mut host), Run::Paused);
    assert!(vm.set_state(0, text("kept")));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    assert_eq!(vm.state("name"), Some(&text("kept")));
}

#[test]
fn what_cannot_be_held_is_refused_while_paused() {
    let limits = Limits {
        memory: 16 * 1024,
        ..Limits::default()
    };
    let mut host = TestHost::default();
    let mut vm = compiled(SLOW, limits);
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    vm.start(Entry::Event(0), Value::None);
    assert_eq!(vm.run(50, &mut host), Run::Paused);
    assert!(!vm.set_state(0, text(&"x".repeat(20_000))));
    assert_eq!(vm.state("name"), Some(&text("old")));
    assert_eq!(finish(&mut vm, &mut host), Run::Done);
    assert_eq!(vm.state("name"), Some(&text("")));
}

#[test]
fn comparing_with_a_budget_says_what_equality_says() {
    let map = |pairs: &[(&str, i64)]| {
        let entries = pairs.iter().map(|&(k, v)| (k.into(), int(v)));
        Value::Map(Rc::new(entries.collect()))
    };
    let list = |v: Vec<Value>| Value::list(v);
    let values = [
        Value::None,
        int(2),
        Value::Float(2.0),
        text("a"),
        list(vec![]),
        list(vec![int(2), list(vec![text("a")])]),
        list(vec![int(2), list(vec![text("b")])]),
        map(&[("a", 1), ("b", 2)]),
        map(&[("b", 2), ("a", 1)]),
        map(&[("a", 1), ("c", 2)]),
    ];
    for a in &values {
        for b in &values {
            assert_eq!(a.eq_within(b, &mut 1000), Some(a == b), "{a:?} {b:?}");
        }
    }
    // 2^31 ways through each, built apart.
    let deep = || (0..31).fold(int(1), |v, _| list(vec![v.clone(), v]));
    let (a, b) = (deep(), deep());
    let mut budget = 10_000;
    assert_eq!(a.eq_within(&b, &mut budget), None);
    assert_eq!(a.eq_within(&a.clone(), &mut 1), Some(true));
}

#[test]
fn equality_and_long_keys() {
    let key = |at: usize| format!("{}b{}", "a".repeat(at), "a".repeat(599 - at));
    let (first, middle, last) = (key(0), key(300), key(599));
    let source = format!(
        "app \"a\"\nstate r = []\nview:\n    button(\"g\", go)\n\
         on go():\n    m = {{\"{first}\": 1, \"{middle}\": 2}}\n    n = {{\"{middle}\": 2, \"{first}\": 1}}\n    \
         r = [m[\"{first}\"], m[\"{middle}\"], has(m, \"{last}\"), m == n, [m, [1]] == [n, [1.0]], [m] != [n]]\n"
    );
    let mut vm = compiled(&source, Limits::default());
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert_eq!(go(&mut vm, Entry::Event(0)), Run::Done);
    let t = Value::Bool;
    let wanted = vec![int(1), int(2), t(false), t(true), t(true), t(false)];
    assert_eq!(vm.state("r"), Some(&Value::list(wanted)));
}
