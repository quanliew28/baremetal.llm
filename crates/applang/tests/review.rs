//! Independent review: see `docs/self-evolution/reviews/REVIEW-1.md`.
//! A test marked `#[ignore = "finding N"]` shows an open defect and fails.

mod vm_support;

use std::rc::Rc;
use std::time::Instant;

use applang::program::{Op, Program};
use applang::verify::{from_bytes, to_bytes, verify};
use applang::vm::{Entry, Fault, Limits, Run, Vm};
use applang::{compile, Value};
use vm_support::{finish, go, TestHost};

fn vm_of(source: &str, limits: Limits) -> Vm {
    let program = compile(source).unwrap_or_else(|d| panic!("{d:?}\n{source}"));
    Vm::new(Rc::new(program), &[], limits).expect("compiled, so it verifies")
}

fn event(vm: &mut Vm, name: &str, argument: Value) -> Run {
    let at = vm.program().events.iter().position(|e| e.name == name);
    vm.start(Entry::Event(at.expect("an event") as u16), argument);
    finish(vm, &mut TestHost::default())
}

fn ints(values: &[i64]) -> Value {
    Value::list(values.iter().map(|&n| Value::Int(n)).collect())
}

fn after_go(body: &str) -> Value {
    let source = format!(
        "app \"a\"\nstate xs = [1, 2]\nfn grow():\n    xs = append(xs, 3)\n    return 9\n\
         view:\n    button(\"g\", go)\n    button(\"b\", bump)\n\
         on bump():\n    xs = append(xs, 3)\n    return 9\non go():\n{body}"
    );
    let mut vm = vm_of(&source, Limits::default());
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert_eq!(event(&mut vm, "go", Value::None), Run::Done);
    vm.state("xs").unwrap().clone()
}

/// Holds: a `fn` called on the right side may change the list being assigned.
#[test]
fn a_function_may_change_the_list_it_is_assigned_into() {
    assert_eq!(after_go("    xs[0] = grow()\n"), ints(&[9, 2, 3]));
    assert_eq!(after_go("    xs[0] += grow()\n"), ints(&[10, 2, 3]));
}

#[test]
fn a_handler_may_change_the_list_it_is_assigned_into() {
    assert_eq!(after_go("    xs[0] = bump()\n"), ints(&[9, 2, 3]));
    assert_eq!(after_go("    xs[0] += bump()\n"), ints(&[10, 2, 3]));
}

/// `n` keys of `length` bytes that differ only at their ends, then 100 looks
/// for the last one.
fn lookups(n: usize, length: usize) -> (u64, f64) {
    let source = "app \"a\"\nstate m = {}\nstate k = \"\"\nstate hits = 0\n\
                  view:\n    button(\"g\", look)\n    button(\"s\", put)\n\
                  on put(key):\n    m[key] = 1\n    k = key\n\
                  on look():\n    i = 0\n    while i < 100:\n        hits += m[k]\n        i += 1\n";
    let mut vm = vm_of(source, Limits::default());
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    let head = "x".repeat(length - 8);
    for i in 0..n {
        let key = Value::text(&format!("{head}{i:08}"));
        assert_eq!(event(&mut vm, "put", key), Run::Done);
    }
    let start = Instant::now();
    assert_eq!(event(&mut vm, "look", Value::None), Run::Done);
    (vm.spent(), start.elapsed().as_secs_f64())
}

#[test]
fn looking_a_key_up_costs_fuel_for_the_bytes_compared() {
    let (spent, seconds) = lookups(100, 16 * 1024);
    let compared = 100 * 100 * 16 * 1024u64;
    println!("spent {spent} units, {seconds:.4} s, {compared} bytes of keys to compare");
    // The other charges for text are 1 unit for at most 64 bytes.
    assert!(
        spent >= compared / 1024,
        "{spent} units for {compared} bytes"
    );
}

#[test]
fn scanning_button_words_costs_fuel() {
    let spent = |words: usize| {
        let source = format!(
            "app \"a\"\nstate w = \"\"\nstate s = \" \"\n\
             view:\n    for i in range(100):\n        buttons(w, press)\n    button(\"x\", press)\n\
             on press():\n    pass\n\
             on fill():\n    for i in range({words}):\n        s += s\n    w = s\n\
             test \"t\":\n    fill()\n    tap(\"x\")\n"
        );
        let mut vm = vm_of(&source, Limits::default());
        assert_eq!(go(&mut vm, Entry::Test(0)), Run::Done);
        vm.spent()
    };
    let (short, long) = (spent(0), spent(15));
    let scanned = 100 * (1u64 << 15);
    assert!(
        long - short >= scanned / 1024,
        "{} more units for {scanned} more bytes scanned",
        long - short
    );
}

#[test]
fn what_compiles_also_verifies_with_long_names() {
    let long = "n".repeat(300);
    let mut refused = Vec::new();
    for source in [
        format!("app \"{long}\"\nview:\n    gap\n"),
        format!("app \"a\"\nview:\n    gap\ntest \"{long}\":\n    expect(true)\n"),
        format!("app \"a\"\nstate {long} = 1\nview:\n    gap\n"),
        format!("app \"a\"\nfn {long}():\n    pass\nview:\n    gap\n"),
    ] {
        if let Ok(program) = compile(&source) {
            refused.extend(verify(&program).err());
        }
    }
    assert_eq!(refused, [], "compiled but refused");
}

#[test]
fn a_bang_before_a_bracketed_left_side_is_refused_too() {
    // `!(a) == b` is `(!a) == b` elsewhere; here it is `not (a == b)`.
    let source = "app \"a\"\nstate r = 0\nview:\n    gap\n\
                  test \"t\":\n    r = !(1) == 2\n";
    assert!(compile(source).is_err(), "it was read as not (1 == 2)");
}

#[test]
fn a_name_set_on_one_way_only_is_none_on_the_other() {
    // LANGUAGE.md: it is allowed, and the name is `none` there.
    let source = "app \"a\"\nstate r = 0\nview:\n    button(\"g\", go)\n\
                  on go():\n    if r > 0:\n        y = 1\n    r = y\n";
    let mut vm = vm_of(source, Limits::default());
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert_eq!(event(&mut vm, "go", Value::None), Run::Done);
    assert_eq!(vm.state("r"), Some(&Value::None));
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
    fn of<'a>(&mut self, words: &[&'a str]) -> &'a str {
        words[self.below(words.len())]
    }
}

fn expression(r: &mut Random, depth: usize) -> String {
    if depth > 2 || r.below(3) == 0 {
        return r
            .of(&[
                "1",
                "0",
                "2.5",
                "\"a\"",
                "s",
                "xs",
                "i",
                "v",
                "true",
                "none",
                "[1, 2]",
                "{\"a\": 1}",
                "9223372036854775807",
            ])
            .into();
    }
    let a = expression(r, depth + 1);
    let b = expression(r, depth + 1);
    match r.below(8) {
        0 => {
            let op = r.of(&[
                "+", "-", "*", "/", "%", "==", "<", "and", "or", "in", "!=", ">=",
            ]);
            format!("({a} {op} {b})")
        }
        1 => format!("(not {a})"),
        2 => format!("-({a})"),
        3 => format!("{}[{b}]", r.of(&["xs", "s", "[1]"])),
        4 => format!("f({a})"),
        5 => format!("h({a})"),
        6 => format!(
            "{}({a})",
            r.of(&["str", "len", "calc", "abs", "keys", "sum", "sort", "num"])
        ),
        _ => format!(
            "{}({a}, {b})",
            r.of(&["append", "has", "remove", "slice", "range", "min", "split"])
        ),
    }
}

fn statements(r: &mut Random, out: &mut String, depth: usize, level: usize, in_view: bool) {
    let pad = "    ".repeat(level);
    for _ in 0..=r.below(3) {
        let e = expression(r, 0);
        let choice = if depth > 2 { r.below(6) } else { r.below(10) };
        match choice {
            0 if !in_view => out.push_str(&format!("{pad}s = {e}\n")),
            1 if !in_view => out.push_str(&format!("{pad}xs[0] += {e}\n")),
            0 | 1 => out.push_str(&format!("{pad}text({e})\n")),
            2 => out.push_str(&format!("{pad}v = {e}\n")),
            3 => out.push_str(&format!(
                "{pad}{}\n",
                r.of(&["break", "continue", "return"])
            )),
            4 if in_view => out.push_str(&format!("{pad}button({e}, h)\n")),
            4 => out.push_str(&format!("{pad}return {e}\n")),
            5 => out.push_str(&format!("{pad}h({e})\n")),
            6 => {
                out.push_str(&format!("{pad}if {e}:\n"));
                statements(r, out, depth + 1, level + 1, in_view);
                out.push_str(&format!("{pad}else:\n"));
                statements(r, out, depth + 1, level + 1, in_view);
            }
            7 => {
                out.push_str(&format!("{pad}for i in {e}:\n"));
                statements(r, out, depth + 1, level + 1, in_view);
            }
            8 => {
                out.push_str(&format!("{pad}while {e}:\n"));
                statements(r, out, depth + 1, level + 1, in_view);
            }
            _ if in_view => {
                out.push_str(&format!("{pad}{}:\n", r.of(&["row", "column", "card"])));
                statements(r, out, depth + 1, level + 1, in_view);
            }
            _ => out.push_str(&format!("{pad}pass\n")),
        }
    }
}

fn source(r: &mut Random) -> String {
    let mut out = String::from("app \"r\"\nstate s = 0\nstate xs = [1, 2]\nfn f(v):\n");
    statements(r, &mut out, 0, 1, false);
    out.push_str("view:\n    v = 0\n    i = 0\n");
    statements(r, &mut out, 0, 1, true);
    out.push_str("on h(v):\n    i = 0\n");
    statements(r, &mut out, 0, 1, false);
    out.push_str("test \"t\":\n    v = 0\n    i = 0\n");
    statements(r, &mut out, 0, 1, false);
    out
}

fn small() -> Limits {
    Limits {
        fuel: 20_000,
        memory: 64 * 1024,
        ..Limits::default()
    }
}

/// Runs every entry; a fault is fine, a "broken program" fault or a state
/// changed by a trap or a view is not.
fn run_all(program: Program, context: &str) {
    let mut vm = Vm::new(Rc::new(program), &[], small()).expect("verified before");
    let entries = [Entry::Init, Entry::View]
        .into_iter()
        .chain((0..vm.program().events.len() as u16).map(Entry::Event))
        .chain((0..vm.program().tests.len() as u16).map(Entry::Test))
        .collect::<Vec<_>>();
    for entry in entries {
        let states = |vm: &Vm| {
            format!(
                "{:?}",
                vm.program()
                    .states
                    .iter()
                    .map(|s| vm.state(s))
                    .collect::<Vec<_>>()
            )
        };
        let before = states(&vm);
        vm.start(entry, Value::Int(1));
        let mut slices = 0;
        let run = loop {
            match vm.run(7, &mut TestHost::default()) {
                Run::Paused => slices += 1,
                done => break done,
            }
            assert!(slices < 100_000, "does not end: {context}");
        };
        let unchanged =
            matches!(run, Run::Trapped(_)) || matches!(entry, Entry::View | Entry::Test(_));
        if let Run::Trapped(trap) = run {
            let broken = matches!(&trap.fault, Fault::Type(t) if t.contains("broken"));
            assert!(!broken, "{trap:?}: {context}");
        }
        if unchanged {
            assert_eq!(states(&vm), before, "{entry:?} changed a state: {context}");
        }
    }
}

/// Holds.
#[test]
fn random_sources_that_compile_verify_and_run() {
    let mut r = Random(0x1234_5678_9abc_def1);
    let mut compiled = 0;
    for _ in 0..20_000 {
        let text = source(&mut r);
        let Ok(program) = compile(&text) else {
            continue;
        };
        compiled += 1;
        assert_eq!(verify(&program), Ok(()), "{text}");
        assert_eq!(from_bytes(&to_bytes(&program)), Ok(program.clone()));
        run_all(program, &text);
    }
    println!("{compiled} of 20000 compiled");
    assert!(compiled > 1_000, "only {compiled} compiled");
}

/// Holds.
#[test]
fn changed_bytecode_that_verifies_runs_without_breaking() {
    let mut r = Random(0xfeed_beef_1234_5677);
    let seeds: Vec<Program> = std::iter::repeat_with(|| source(&mut r))
        .filter_map(|s| compile(&s).ok())
        .take(200)
        .collect();
    let mut accepted = 0;
    for round in 0..100_000 {
        let mut program = seeds[r.below(seeds.len())].clone();
        for _ in 0..=r.below(3) {
            let f = r.below(program.functions.len());
            let n = program.functions[f].code.len();
            let at = r.below(n);
            let other = program.functions[r.below(program.functions.len())].clone();
            let code = &mut program.functions[f].code;
            match r.below(5) {
                0 => code[at] = other.code[r.below(other.code.len())],
                1 => code.swap(at, r.below(n)),
                2 => code[at] = Op::Jump(r.below(n) as u16),
                3 => code[at] = [Op::Pop, Op::Dup, Op::Close, Op::Return, Op::Iterate][r.below(5)],
                _ => {
                    if let Op::Jump(t)
                    | Op::JumpIfFalse(t)
                    | Op::JumpIfFalseKeep(t)
                    | Op::JumpIfTrueKeep(t)
                    | Op::Next(t) = &mut code[at]
                    {
                        *t = r.below(n) as u16;
                    }
                }
            }
        }
        if verify(&program).is_ok() {
            accepted += 1;
            run_all(program, &format!("round {round}"));
        }
    }
    println!("{accepted} changed programs were accepted");
    assert!(accepted > 1_000, "only {accepted} accepted");
}

mod allocations {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        /// Bytes this thread holds, and the most it held.
        pub static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
    }

    struct Counting;

    fn count(change: isize) {
        let _ = HELD.try_with(|held| {
            let (now, most) = held.get();
            held.set((now + change, most.max(now + change)));
        });
    }

    // SAFETY: every call goes to the system's allocator with the same arguments.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            count(layout.size() as isize);
            // SAFETY: the caller's promise is passed on.
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
            count(-(layout.size() as isize));
            // SAFETY: the caller's promise is passed on.
            unsafe { System.dealloc(at, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;
}

#[test]
fn showing_a_nested_list_stays_near_the_memory_limit() {
    // 30 lists of 3001, each the first item of the next.
    let source = "app \"a\"\nstate x = []\nstate s = \"\"\nview:\n    button(\"g\", show)\n\
                  on show():\n    base = range(3000)\n    y = base\n    \
                  for i in range(30):\n        y = [y] + base\n    x = y\n    s = str(x)\n";
    let limits = Limits {
        fuel: 20_000_000,
        ..Limits::default()
    };
    let mut vm = vm_of(source, limits);
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    let start = allocations::HELD.get().0;
    allocations::HELD.set((start, start));
    let run = event(&mut vm, "show", Value::None);
    let most = (allocations::HELD.get().1 - start) as usize;
    println!("{run:?}: {most} bytes at most, limit {}", limits.memory);
    // The other bombs are held to twice the limit.
    assert!(most <= 2 * limits.memory, "{most} bytes");
}

/// Holds: every widget, also those with a state or a handler, which
/// `every_widget_takes_any_value` leaves out.
#[test]
fn every_widget_takes_any_value_beside_its_state_and_handler() {
    use applang::widgets::{Param, WIDGETS};
    let values = [
        "none",
        "true",
        "0",
        "-1",
        "9223372036854775807",
        "2.5",
        "\"\"",
        "\"a b\"",
        "[]",
        "[1, \"a\", []]",
        "{\"a\": 1}",
    ];
    let mut r = Random(77);
    for info in WIDGETS {
        for _ in 0..300 {
            let args: Vec<&str> = info
                .params
                .iter()
                .filter_map(|p| match p {
                    Param::State => Some("s"),
                    Param::Handler | Param::OptionalHandler => Some("go"),
                    Param::Value => Some(r.of(&values)),
                    Param::Option(_) => None,
                })
                .collect();
            let mut line = format!("{}({})", info.name, args.join(", "));
            if info.holds {
                line += ":\n        pass";
            }
            if matches!(info.name, "line" | "rect" | "circle" | "label") {
                line = format!("canvas(9):\n        {line}");
            }
            let source = format!(
                "app \"a\"\nstate s = 0\nview:\n    {line}\non go():\n    pass\n\
                 test \"t\":\n    enter(s, {})\n    tap({})\n",
                r.of(&values),
                r.of(&values)
            );
            let program = compile(&source).unwrap_or_else(|d| panic!("{d:?}\n{source}"));
            run_all(program, &source);
        }
    }
}
