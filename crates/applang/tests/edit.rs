//! Edits to an app.

use applang::ast::App;
use applang::compile::compile;
use applang::diagnostic::Kind;
use applang::edit::{apply, outline, parse_edits, Edit, Where};
use applang::parser::parse;
use applang::print::print;

const APP: &str = r#"app "Count"

state n = 0

view:
    text(n)
    row:
        button("+", more)
    if n > 0:
        button("reset", reset)

on more():
    n += 1

on reset():
    if n > 0:
        n = 0
"#;

fn app() -> App {
    let parsed = parse(APP);
    assert!(parsed.diagnostics.is_empty());
    parsed.app
}

fn after(edits: &str) -> String {
    let edits = parse_edits(edits).unwrap_or_else(|d| panic!("{d}"));
    let new = apply(&app(), &edits).unwrap_or_else(|d| panic!("{d}"));
    let source = print(&new);
    assert!(compile(&source).is_ok());
    source
}

#[test]
fn the_outline_numbers_widgets_and_lines() {
    assert_eq!(
        outline(&app()),
        "app \"Count\"\nstate n = 0\nview:\n  1 text(n)\n  2 row:\n    3 button(\"+\", more)\n  \
         if n > 0:\n    4 button(\"reset\", reset)\non more():\n  1 n += 1\non reset():\n  \
         1 if n > 0:\n    2 n = 0\n"
    );
}

#[test]
fn a_pass_line_has_a_number_too() {
    let edits = parse_edits("add_line_to more start pass").unwrap();
    let new = apply(&app(), &edits).unwrap();
    assert!(outline(&new).contains("on more():\n  1 pass\n  2 n += 1\n"));
    let edits = parse_edits("add_line_to more after 2 n = 0").unwrap();
    assert!(print(&apply(&new, &edits).unwrap()).contains("    n += 1\n    n = 0\n"));
}

#[test]
fn states_names_and_permissions() {
    let source = after(
        "rename_app \"Sum\"\nadd_uses time\nadd_uses time\nadd_state t = now()\nset_state n = 5\n",
    );
    assert!(source.starts_with("app \"Sum\"\nuses time\n\nstate n = 5\nstate t = now()\n"));
}

#[test]
fn widgets_go_where_they_are_said_to() {
    let source = after(
        "add_widget start title(\"T\")\nadd_widget end gap()\nadd_widget in 3 text(\"in\")\n\
         add_widget before 2 text(\"before\")\nadd_widget after 6 text(\"after\")\n",
    );
    assert!(
        source.contains(
            "view:\n    title(\"T\")\n    text(\"before\")\n    text(n)\n    row:\n        \
             button(\"+\", more)\n        text(\"in\")\n        text(\"after\")\n    \
             if n > 0:\n        button(\"reset\", reset)\n    gap()\n"
        ),
        "{source}"
    );
}

#[test]
fn replace_remove_and_options() {
    let source = after(
        "replace_widget 2 column:\nset_option 1 size=\"large\"\nset_option 1 color=\"good\"\n\
         set_option 1 size=none\nset_option 3 label=\"add\"\nremove_widget 4\n",
    );
    assert!(source.contains(
        "view:\n    text(n, color=\"good\")\n    column:\n        button(\"add\", more)\n    \
         if n > 0:\n        pass\n"
    ));
}

#[test]
fn a_new_holder_is_filled() {
    let source = after("add_widget end card:\nadd_widget in 5 text(\"x\")\n");
    assert!(
        source.contains("    card:\n        text(\"x\")\n"),
        "{source}"
    );
}

#[test]
fn handlers_and_functions() {
    let source = after(
        "add_function twice(x)\n    return x * 2\nend\n\
         add_handler jump():\n    n = twice(n)\n    if n > 9:\n        n = 0\nend\n\
         add_widget end button(\"j\", jump)\n\
         replace_handler on more()\n    n += 2\nend\n\
         add_line_to more start a = 1\nadd_line_to more end n += a\n\
         add_line_to reset after 2 n = 0\nadd_line_to reset before 1 pass\n\
         remove_widget 4\nremove_handler reset\n",
    );
    assert!(source.contains("fn twice(x):\n    return x * 2\n"));
    assert!(source.contains("on more():\n    a = 1\n    n += 2\n    n += a\n"));
    assert!(source.contains("on jump():\n    n = twice(n)\n    if n > 9:\n        n = 0\n"));
    assert!(!source.contains("on reset"));
}

#[test]
fn all_or_nothing() {
    let old = app();
    let cases = [
        ("add_state n = 1", Kind::Duplicate),
        ("set_state m = 1", Kind::UnknownName),
        ("add_widget end text(m)", Kind::UnknownName),
        ("add_widget end button(\"x\", gone)", Kind::UnknownName),
        ("add_widget after 9 gap()", Kind::UnknownName),
        ("add_widget in 1 gap()", Kind::NotAllowed),
        ("remove_widget 0", Kind::UnknownName),
        ("remove_handler more", Kind::UnknownName),
        ("set_option 1 step=2", Kind::WrongArguments),
        ("add_state t = now()", Kind::NotAllowed),
        ("add_line_to more end tap(\"x\")", Kind::NotAllowed),
    ];
    for (text, kind) in cases {
        let mut edits = parse_edits("set_state n = 3").unwrap();
        edits.extend(parse_edits(text).unwrap());
        let found = apply(&old, &edits).expect_err(text);
        assert_eq!(found.kind, kind, "{text}: {found}");
        assert_eq!(old, app());
    }
}

#[test]
fn faulty_edit_text_says_where() {
    for (text, line) in [
        ("shout \"x\"", 1),
        ("remove_widget 1\nremove_widget x", 2),
        ("add_widget end n = 1", 1),
        ("add_widget middle gap()", 1),
        ("add_handler a()\n    pass\n", 1),
        ("add_state = 1", 1),
        ("add_uses camera", 1),
        ("remove_widget 1 2", 1),
        ("    pass", 1),
    ] {
        let found = parse_edits(text).expect_err(text);
        assert_eq!(found.line, line, "{text}: {found}");
        assert!(found.hint.is_some(), "{text}");
    }
}

#[test]
fn the_text_form_reads_back() {
    let text = "```\nrename_app \"N\"\nadd_uses ai\nadd_state a = [1, {\"k\": 2.5}]\n\
        set_state a = -3\nadd_widget in 2 card(title=\"c\"):\nreplace_widget 1 row:\n\
        remove_widget 3\nset_option 2 size=\"small\"\nadd_handler h(x)\n    if x:\n        pass\n    \
        else:\n        x = 1\nend\nreplace_handler h()\n    pass\nend\nadd_function f(a, b)\n    \
        return a\nend\nadd_line_to h after 1 x += 1\nremove_handler h\n```\n";
    let edits = parse_edits(text).unwrap_or_else(|d| panic!("{d}"));
    assert_eq!(edits.len(), 13);
    let written: String = edits.iter().map(|e| format!("{e}\n")).collect();
    assert_eq!(parse_edits(&written).unwrap(), edits, "{written}");
    assert!(matches!(
        edits[4],
        Edit::AddWidget {
            at: Where::In(2),
            ..
        }
    ));
}

#[test]
fn mangled_edits_never_panic() {
    let base = "add_widget in 2 text(n)\nadd_handler h()\n    n += 1\nend\nremove_widget 3\n\
        set_option 1 size=\"large\"\nadd_line_to more after 1 n = 0\nreplace_widget 2 row:\n";
    let pieces = [
        "(",
        ")",
        "\n",
        "    ",
        "\"",
        "end",
        "9999999999999999999",
        " ",
        ":",
        "=",
        "in ",
        "x",
    ];
    let mut seed = 99u64;
    let mut next = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let old = app();
    for _ in 0..5000 {
        let mut text = base.to_string();
        for _ in 0..=next(3) {
            let at = next(text.len());
            if next(2) == 0 {
                text.insert_str(at, pieces[next(pieces.len())]);
            } else {
                text.remove(at);
            }
        }
        if let Ok(edits) = parse_edits(&text) {
            let _ = apply(&old, &edits);
        }
    }
}
