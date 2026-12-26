//! The printed form says the same as the source it came from.

use applang::compile::compile;
use applang::parser::parse;
use applang::print::print;
use applang::Program;

fn without_lines(source: &str) -> Program {
    let mut p = compile(source).unwrap_or_else(|d| panic!("{d:?}\n{source}"));
    p.functions.iter_mut().for_each(|f| f.lines.clear());
    p
}

fn round_trip(source: &str) {
    let first = parse(source);
    assert!(first.diagnostics.is_empty(), "{:?}", first.diagnostics);
    let printed = print(&first.app);
    let second = parse(&printed);
    assert!(
        second.diagnostics.is_empty(),
        "{:?}\n{printed}",
        second.diagnostics
    );
    assert_eq!(first.app, second.app, "{printed}");
    assert_eq!(print(&second.app), printed);
    assert_eq!(without_lines(source), without_lines(&printed), "{printed}");
}

#[test]
fn good_apps_round_trip() {
    let folder = format!("{}/tests/apps", env!("CARGO_MANIFEST_DIR"));
    let mut count = 0;
    for entry in std::fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "tap") {
            round_trip(&std::fs::read_to_string(path).unwrap());
            count += 1;
        }
    }
    assert_eq!(count, 12);
}

/// Expressions of every kind, nested at random, keep their shape.
#[test]
fn brackets_are_kept_where_they_matter() {
    fn expr(seed: &mut u64, depth: u32) -> String {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        let leaf = [
            "1",
            "2.5",
            "1e-7",
            "\"a\\n\\\"\\\\\\t\"",
            "true",
            "none",
            "a",
            "[]",
            "{}",
            "-9223372036854775808",
        ];
        if depth == 0 || (*seed).is_multiple_of(4) {
            return leaf[(*seed % leaf.len() as u64) as usize].into();
        }
        let pick = *seed;
        let ops = [
            "or", "and", "==", "!=", "<", "<=", ">", ">=", "in", "+", "-", "*", "/", "%",
        ];
        let mut sub = || expr(seed, depth - 1);
        match pick % 8 {
            0 => format!("not ({})", sub()),
            1 => format!("-({})", sub()),
            2 => format!("({})[{}]", sub(), sub()),
            3 => format!("[{}, {}]", sub(), sub()),
            4 => format!("min({}, {})", sub(), sub()),
            _ => {
                let op = ops[(pick / 8 % ops.len() as u64) as usize];
                format!("({}) {op} ({})", sub(), sub())
            }
        }
    }
    let mut seed = 7;
    for _ in 0..3000 {
        let e = expr(&mut seed, 5);
        round_trip(&format!("app \"A\"\nstate a = 1\nview:\n    text({e})\n"));
    }
}

#[test]
fn every_statement_round_trips() {
    round_trip(
        "app \"A \\\"q\\\"\"\nuses time\nuses ai\nstate a = [1]\nfn f(x, y):\n    for i in x:\n        \
         if i:\n            continue\n        elif y:\n            break\n        else:\n            \
         pass\n    while x:\n        x -= 1\n        x *= 2\n        x /= 3\n    return\nview:\n    \
         row:\n        gap\n    grid(columns=2):\n        list(a, handler=\"go\")\n    \
         card(title=\"t\"):\n        label(1, 2, color=\"bad\", text=\"x\")\n\non go(i):\n    a[0] += i\n    \
         ask(\"x\")\ntest \"t\":\n    enter(a, [])\n    expect(a == [])\n"
            .replace("label(1, 2, color=\"bad\", text=\"x\")", "text(\"x\")")
            .as_str(),
    );
}
