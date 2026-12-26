//! Lexer, parser, checks and code.

use std::panic::catch_unwind;
use std::rc::Rc;
use std::time::Instant;

use applang::compile::{compile, compile_with_notes, MAX_DIAGNOSTICS};
use applang::diagnostic::{Diagnostic, Kind};
use applang::program::*;
use applang::vm::{Entry, Limits, Run, Vm};
use applang::widgets::{Widget, WIDGETS};
use applang::Value;
use vm_support::go;

mod vm_support;

/// Walks every path of every function: jumps stay inside, the stack never
/// runs dry, has one depth at each instruction and holds just the result at a
/// return, containers are closed, and every index names something.
fn check(p: &Program) {
    assert!(p.functions.len() <= MAX_FUNCTIONS);
    assert!(p.consts.len() <= MAX_CONSTS);
    assert!(p.states.len() <= MAX_STATES);
    assert!(p.functions.iter().map(|f| f.code.len()).sum::<usize>() <= MAX_CODE);
    let entries = [p.init, p.view]
        .into_iter()
        .chain(p.events.iter().map(|e| e.function))
        .chain(p.tests.iter().map(|t| t.function));
    for f in entries {
        assert!(usize::from(f) < p.functions.len());
    }
    for f in &p.functions {
        assert_eq!(f.code.len(), f.lines.len(), "{}", f.name);
        assert!(f.params <= f.locals && usize::from(f.locals) <= MAX_LOCALS);
        let mut seen: Vec<Option<(usize, usize)>> = vec![None; f.code.len()];
        let mut todo = vec![(0usize, 0usize, 0usize)];
        let mut most = 0;
        while let Some((i, depth, open)) = todo.pop() {
            assert!(i < f.code.len(), "{}: runs off the end", f.name);
            if let Some(was) = seen[i] {
                assert_eq!(was, (depth, open), "{} at {i}", f.name);
                continue;
            }
            seen[i] = Some((depth, open));
            let op = f.code[i];
            let take = |n: usize| {
                assert!(depth >= n, "{} at {i}: {op:?} on {depth}", f.name);
                depth - n
            };
            let mut open_after = open;
            let after = match op {
                Op::Const(c) => {
                    assert!(usize::from(c) < p.consts.len());
                    depth + 1
                }
                Op::Int(_) | Op::None | Op::True | Op::False => depth + 1,
                Op::LoadLocal(l) => {
                    assert!(l < f.locals);
                    depth + 1
                }
                Op::LoadState(s) => {
                    assert!(usize::from(s) < p.states.len());
                    depth + 1
                }
                Op::StoreLocal(l) => {
                    assert!(l < f.locals);
                    take(1)
                }
                Op::StoreState(s) => {
                    assert!(usize::from(s) < p.states.len());
                    take(1)
                }
                Op::Pop | Op::JumpIfFalse(_) | Op::Tap | Op::Expect => take(1),
                Op::Enter => take(2),
                Op::Dup => take(1) + 2,
                Op::Neg | Op::Not | Op::Iterate => take(1) + 1,
                Op::JumpIfFalseKeep(_) | Op::JumpIfTrueKeep(_) => take(1),
                Op::Add
                | Op::Sub
                | Op::Mul
                | Op::Div
                | Op::Mod
                | Op::Eq
                | Op::Ne
                | Op::Lt
                | Op::Le
                | Op::Gt
                | Op::Ge
                | Op::Index => take(2) + 1,
                Op::SetIndex => take(3) + 1,
                Op::List(n) => take(n.into()) + 1,
                Op::Map(n) => take(2 * usize::from(n)) + 1,
                Op::Next(_) => take(1) + 2,
                Op::Call(t) => {
                    let callee = &p.functions[usize::from(t)];
                    take(callee.params.into()) + 1
                }
                Op::Builtin(_, n) | Op::Host(_, n) => take(n.into()) + 1,
                Op::Widget(w) => {
                    let info = WIDGETS.iter().find(|i| i.widget == w).unwrap();
                    open_after += usize::from(info.holds);
                    take(info.params.len())
                }
                Op::Close => {
                    assert!(open > 0, "{}: nothing to close", f.name);
                    open_after -= 1;
                    depth
                }
                Op::Jump(_) => depth,
                Op::Return => {
                    assert_eq!((depth, open), (1, 0), "{} at {i}", f.name);
                    continue;
                }
            };
            most = most.max(after);
            match op {
                Op::Jump(t) => todo.push((t.into(), after, open)),
                Op::JumpIfFalse(t) => todo.push((t.into(), after, open)),
                Op::JumpIfFalseKeep(t) | Op::JumpIfTrueKeep(t) => {
                    todo.push((t.into(), depth, open))
                }
                Op::Next(t) => todo.push((t.into(), depth - 1, open)),
                _ => {}
            }
            if !matches!(op, Op::Jump(_)) {
                todo.push((i + 1, after, open_after));
            }
        }
        assert!(seen.iter().all(Option::is_some), "{}: dead code", f.name);
        assert_eq!(usize::from(f.stack), most, "{}", f.name);
        assert!(most <= MAX_STACK);
    }
}

fn apps(folder: &str) -> Vec<(String, String)> {
    let path = format!("{}/tests/apps/{folder}", env!("CARGO_MANIFEST_DIR"));
    let mut found: Vec<_> = std::fs::read_dir(path)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "tap"))
        .map(|p| {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            (name, std::fs::read_to_string(p).unwrap())
        })
        .collect();
    found.sort();
    found
}

fn program(source: &str) -> Program {
    let p = compile(source).unwrap_or_else(|d| panic!("{}\n{source}", show(&d)));
    check(&p);
    p
}

fn show(found: &[Diagnostic]) -> String {
    found.iter().map(|d| format!("{d}\n")).collect()
}

fn first(source: &str) -> Diagnostic {
    let found = compile(source).expect_err(source);
    found.into_iter().next().expect("a diagnostic")
}

fn code<'a>(p: &'a Program, name: &str) -> &'a [Op] {
    &p.functions.iter().find(|f| f.name == name).unwrap().code
}

#[test]
fn good_apps_compile() {
    let good = apps("");
    assert_eq!(good.len(), 12);
    for (name, source) in good {
        let (p, notes) =
            compile_with_notes(&source).unwrap_or_else(|d| panic!("{name}:\n{}", show(&d)));
        check(&p);
        assert!(notes.is_empty(), "{name}: {}", show(&notes));
        assert!(!p.tests.is_empty(), "{name} has no test");
        assert_eq!(compile(&source).unwrap(), p, "{name}: not deterministic");
    }
}

#[test]
fn faulty_apps_say_what_is_wrong() {
    let bad = apps("bad");
    assert_eq!(bad.len(), 30);
    let mut wrong = String::new();
    for (name, source) in bad {
        let expect = source.lines().next().unwrap();
        let expect = expect.strip_prefix("# expect: ").unwrap();
        let mut parts = expect.splitn(3, ' ');
        let line: u32 = parts.next().unwrap().parse().unwrap();
        let kind = parts.next().unwrap();
        let text = parts.next().unwrap();
        match compile(&source) {
            Ok(_) => wrong += &format!("{name}: compiled\n"),
            Err(found) => {
                let hit = found.iter().any(|d| {
                    d.line == line && d.kind.name() == kind && d.to_string().contains(text)
                });
                if !hit || found.len() > MAX_DIAGNOSTICS {
                    wrong += &format!("{name}: {}", show(&found));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong}");
}

#[test]
fn forgiving_where_nothing_is_ambiguous() {
    let strict = "app \"A\"\nstate a = true\nstate b = none\nview:\n    button(\"C\", clear)\n\
        \x20   button(\"D\", press)\n\non clear():\n    a = not a and b != 1 or false\n\n\
        on press(key):\n    b = key\n\nfn f(x):\n    return x\n";
    let loose = "```tap\napp \"A\"\nstate a = True\nstate b = None\nview:\n\
        \tbutton(label=\"C\", action=clear())\n\tbutton(\"D\", on=\"press\")\n\non clear:\n\
        \ta = !a && b <> 1 || False  # comment\n\npress(key):\n\tb = key\n\ndef f(x):\n\
        \treturn x\n```\n";
    let mut one = program(strict);
    let mut two = program(loose);
    for p in [&mut one, &mut two] {
        p.functions.iter_mut().for_each(|f| f.lines.clear());
    }
    assert_eq!(one, two);
}

#[test]
fn code_has_the_shape_the_machine_expects() {
    let p = program(
        "app \"A\"\nstate a = 2 + 3 * 4\nstate big = 9223372036854775807 + 1\n\
         state low = -9223372036854775808\nview:\n    text(a or big and low)\n",
    );
    assert_eq!(code(&p, "init")[..2], [Op::Int(14), Op::StoreState(0)]);
    // An overflow is left for the machine to find.
    assert!(code(&p, "init").contains(&Op::Add));
    assert!(p.consts.contains(&Const::Int(i64::MIN)));
    assert_eq!(
        code(&p, "view")[..5],
        [
            Op::LoadState(0),
            Op::JumpIfTrueKeep(5),
            Op::LoadState(1),
            Op::JumpIfFalseKeep(5),
            Op::LoadState(2),
        ]
    );
}

#[test]
fn loops_and_blocks_leave_the_stack_and_the_view_in_order() {
    let p = program(
        "app \"A\"\nstate a = [1, 2]\nview:\n    for x in a:\n        row:\n            \
         for y in a:\n                card():\n                    if y == 1:\n                        \
         break\n                    if y == 2:\n                        continue\n                    \
         if y == 3:\n                        return\n                    text(y)\n            \
         if x == 2:\n                break\n\non go():\n    for x in a:\n        for y in a:\n            \
         while true:\n                return x + y\n",
    );
    let view = code(&p, "view");
    assert!(view.contains(&Op::Widget(Widget::Row)));
    assert!(view.iter().filter(|op| **op == Op::Close).count() >= 4);
    assert_eq!(
        code(&p, "go").iter().filter(|op| **op == Op::Pop).count(),
        2
    );
}

#[test]
fn in_and_item_assignment() {
    let p = program(
        "app \"A\"\nstate a = [1, 2]\nstate m = {\"k\": 1}\nstate b = [1, 2]\nstate found = []\n\
         view:\n    button(\"g\", go)\n\non go():\n    a[0] += 2\n    m[\"k\"] = 3\n    \
         m[\"n\"] = 4\n    b[g()] += g()\n    found = [2 in a, 9 in a, \"n\" in m, \"z\" in m, \
         \"el\" in \"hello\", false in [2 in [1]], 1 in [3, 2 in [2]]]\n\n\
         fn g():\n    b = append(b, 7)\n    return 1\n",
    );
    assert!(code(&p, "go").contains(&Op::SetIndex));
    let mut vm = Vm::new(Rc::new(p), &[], Limits::default()).unwrap();
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    assert_eq!(go(&mut vm, Entry::Event(0)), Run::Done);
    let ints = |v: &[i64]| Value::list(v.iter().map(|&n| Value::Int(n)).collect());
    assert_eq!(vm.state("a"), Some(&ints(&[3, 2])));
    // The index and the value each grew the list before it was changed.
    assert_eq!(vm.state("b"), Some(&ints(&[1, 3, 7, 7])));
    let entries = [("k", 3), ("n", 4)].map(|(k, v)| (k.into(), Value::Int(v)));
    assert_eq!(vm.state("m"), Some(&Value::Map(Rc::new(entries.to_vec()))));
    let found = [true, false, true, false, true, true, false].map(Value::Bool);
    assert_eq!(vm.state("found"), Some(&Value::list(found.to_vec())));
}

#[test]
fn long_lists_fit_the_stack() {
    let items = vec!["1"; 1000].join(", ");
    let p = program(&format!(
        "app \"A\"\nstate a = [{items}]\nview:\n    gap()\n"
    ));
    assert!(usize::from(p.functions[usize::from(p.init)].stack) <= 70);
}

#[test]
fn several_faults_come_in_the_order_of_lines() {
    let found =
        compile("app \"A\"\nview:\n    text(one)\n\nstate x = (\n\non go():\n    two = three\n")
            .unwrap_err();
    let lines: Vec<u32> = found.iter().map(|d| d.line).collect();
    assert_eq!(lines, [3, 5, 8], "{}", show(&found));
    let many: String = (0..40).map(|i| format!("    text(n{i})\n")).collect();
    let found = compile(&format!("app \"A\"\nview:\n{many}")).unwrap_err();
    assert_eq!(found.len(), MAX_DIAGNOSTICS);
}

#[test]
fn a_block_that_cannot_be_read_causes_no_further_faults() {
    let found = compile(
        "app \"A\"\nstate a = 1 +\nview:\n    text(a)\n    button(\"x\", go)\n\non go():\n    a = = 1\n",
    )
    .unwrap_err();
    let lines: Vec<u32> = found.iter().map(|d| d.line).collect();
    assert_eq!(lines, [2, 8], "{}", show(&found));
}

#[test]
fn an_unused_handler_is_only_a_note() {
    let (_, notes) =
        compile_with_notes("app \"A\"\nview:\n    gap()\n\non lost():\n    pass\n").unwrap();
    assert_eq!(notes.len(), 1);
    assert!(notes[0].message.contains("lost"));
}

#[test]
fn hostile_sources_end_in_a_diagnostic() {
    let head = "app \"A\"\nview:\n    text(";
    let cases = [
        format!("{head}{}1{})\n", "(".repeat(30_000), ")".repeat(30_000)),
        format!("{head}{}1)\n", "[".repeat(60_000)),
        format!("{head}{}1)\n", "not ".repeat(15_000)),
        format!("{head}{}1)\n", "-".repeat(60_000)),
        format!("{head}1{})\n", " + 1".repeat(15_000)),
        format!("{head}a{})\n", "[0]".repeat(20_000)),
        format!("app \"A\"\nview:\n{}", "    gap()\n".repeat(20_000)),
    ];
    for source in &cases {
        let start = Instant::now();
        let found = first(source);
        assert!(
            matches!(found.kind, Kind::TooLarge | Kind::UnknownName),
            "{found}"
        );
        assert!(start.elapsed().as_secs() < 5);
    }
    let mut deep = String::from("app \"A\"\nview:\n");
    for level in 1..200 {
        deep += &format!("{}if 1:\n", " ".repeat(level));
    }
    assert_eq!(first(&deep).kind, Kind::TooLarge);
    let states: String = (0..129).map(|i| format!("state s{i} = 0\n")).collect();
    let many = format!("app \"A\"\n{states}view:\n    gap()\n");
    assert_eq!(first(&many).kind, Kind::TooLarge);
    let locals: String = (0..129).map(|i| format!("    l{i} = 0\n")).collect();
    let many = format!("app \"A\"\nview:\n{locals}");
    assert_eq!(first(&many).kind, Kind::TooLarge);
    let functions: String = (0..255)
        .map(|i| format!("fn f{i}():\n    pass\n"))
        .collect();
    let many = format!("app \"A\"\nview:\n    gap()\n{functions}");
    assert_eq!(first(&many).kind, Kind::TooLarge);
    for source in [
        "",
        "\n\n# only\n",
        "```\n```",
        "\u{feff}",
        "app",
        "app \"A\"",
    ] {
        assert!(!compile(source).unwrap_err().is_empty(), "{source:?}");
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

const PIECES: &[&str] = &[
    "(",
    ")",
    "[",
    "]",
    "{",
    "}",
    ":",
    ",",
    "=",
    "==",
    "+",
    "-",
    "*",
    "/",
    "%",
    "!",
    ".",
    "\"",
    "'",
    "\\",
    "#",
    "\n",
    "\n    ",
    "\t",
    "    ",
    " ",
    "if ",
    "else:",
    "elif ",
    "for ",
    " in ",
    "while ",
    "return ",
    "break",
    "continue",
    "pass",
    "not ",
    " and ",
    "on ",
    "fn ",
    "state ",
    "view:",
    "test \"t\":",
    "uses ",
    "app ",
    "row:",
    "canvas(9):",
    "button(\"b\", press)",
    "text(x)",
    "tap(\"1\")",
    "enter(shown, 1)",
    "expect(x)",
    "x",
    "shown",
    "press",
    "9999999999",
    "9223372036854775808",
    "1e999",
    "```",
    "é",
    "\0",
];

fn mutate(source: &str, random: &mut Random) -> String {
    let mut text: Vec<char> = source.chars().collect();
    for _ in 0..=random.below(4) {
        let at = random.below(text.len() + 1);
        match random.below(6) {
            0 => {
                let end = (at + 1 + random.below(12)).min(text.len());
                text.drain(at.min(end)..end);
            }
            1 | 2 => {
                let piece = PIECES[random.below(PIECES.len())];
                text.splice(at..at, piece.chars());
            }
            3 => {
                let whole: String = text.iter().collect();
                let mut lines: Vec<&str> = whole.split('\n').collect();
                let a = random.below(lines.len());
                let b = random.below(lines.len());
                match random.below(3) {
                    0 => lines.swap(a, b),
                    1 => lines.insert(a, lines[b]),
                    _ => {
                        lines.remove(a);
                    }
                }
                text = lines.join("\n").chars().collect();
            }
            4 => {
                // Indent or dedent one line.
                let start = text[..at]
                    .iter()
                    .rposition(|c| *c == '\n')
                    .map_or(0, |i| i + 1);
                if random.below(2) == 0 {
                    text.splice(start..start, "    ".chars());
                } else {
                    while text.get(start) == Some(&' ') {
                        text.remove(start);
                    }
                }
            }
            _ => {
                let end = (at + random.below(40)).min(text.len());
                let copy: Vec<char> = text[at.min(end)..end].to_vec();
                let to = random.below(text.len() + 1);
                text.splice(to..to, copy);
            }
        }
    }
    text.into_iter().collect()
}

/// An eighth of the 100 000 cases; the parts run side by side.
fn mutated(part: u64) {
    let good = apps("");
    let mut random = Random(0x9E37_79B9_7F4A_7C15 ^ (part + 1));
    for case in 0..100_000 / 8 {
        let source = mutate(&good[random.below(good.len())].1, &mut random);
        let start = Instant::now();
        let outcome = catch_unwind(|| match compile(&source) {
            Ok(p) => check(&p),
            Err(found) => {
                assert!(!found.is_empty() && found.len() <= MAX_DIAGNOSTICS);
                assert!(found.windows(2).all(|w| w[0].line <= w[1].line));
            }
        });
        assert!(outcome.is_ok(), "part {part} case {case}:\n{source}");
        assert!(start.elapsed().as_secs() < 2, "slow:\n{source}");
    }
}

macro_rules! mutated {
    ($($name:ident $part:literal),*) => {$(
        #[test]
        fn $name() {
            mutated($part);
        }
    )*};
}

mutated!(
    mutated_0 0, mutated_1 1, mutated_2 2, mutated_3 3,
    mutated_4 4, mutated_5 5, mutated_6 6, mutated_7 7
);

#[test]
fn a_bang_takes_more_than_one_value_only_in_brackets() {
    let app = |e: &str| format!("app \"A\"\nstate a = 1\nview:\n    text({e})\n");
    for e in [
        "!a + 1",
        "!(a) + 1",
        "!a * 2",
        "!a in [1]",
        "!(a) == (a)",
        "!(a)[0] < 1",
    ] {
        let found = first(&app(e));
        assert!(found.message.contains("two ways"), "{e}: {found}");
    }
    for e in [
        "!a",
        "!(a + 1)",
        "!(a == (1))",
        "!((a) < 2)",
        "!(a) and a",
        "not a + 1",
    ] {
        program(&app(e));
    }
}
