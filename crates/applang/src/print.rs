//! A syntax tree as source, in one fixed form.

use alloc::string::String;
use core::fmt::Write;

use crate::ast::*;
use crate::program::USES;

/// The source of `app`: four spaces to a level, the parts in the order app,
/// uses, states, functions, view, handlers, tests.
pub fn print(app: &App) -> String {
    let mut out = String::from("app ");
    text(&mut out, &app.name);
    out.push('\n');
    if !app.uses.is_empty() {
        uses_line(&mut out, app);
    }
    if !app.states.is_empty() {
        out.push('\n');
    }
    for state in &app.states {
        state_line(&mut out, state);
        out.push('\n');
    }
    for f in &app.functions {
        out.push('\n');
        function(&mut out, "fn", f);
    }
    if let Some(view) = &app.view {
        out.push_str("\nview:\n");
        block(&mut out, &view.body, 1);
    }
    for h in &app.handlers {
        out.push('\n');
        function(&mut out, "on", h);
    }
    for test in &app.tests {
        out.push_str("\ntest ");
        text(&mut out, &test.name);
        out.push_str(":\n");
        block(&mut out, &test.body, 1);
    }
    out
}

pub(crate) fn uses_line(out: &mut String, app: &App) {
    out.push_str("uses ");
    for (i, (wanted, _)) in app.uses.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        if let Some((name, _)) = USES.iter().find(|(_, u)| u == wanted) {
            out.push_str(name);
        }
    }
    out.push('\n');
}

pub(crate) fn state_line(out: &mut String, state: &State) {
    out.push_str("state ");
    out.push_str(&state.name);
    out.push_str(" = ");
    expr(out, &state.value, 0);
}

pub(crate) fn signature(out: &mut String, f: &Func) {
    out.push_str(&f.name);
    out.push('(');
    out.push_str(&f.params.join(", "));
    out.push(')');
}

fn function(out: &mut String, word: &str, f: &Func) {
    out.push_str(word);
    out.push(' ');
    signature(out, f);
    out.push_str(":\n");
    block(out, &f.body, 1);
}

fn indent(out: &mut String, level: usize) {
    for _ in 0..level {
        out.push_str("    ");
    }
}

fn block(out: &mut String, body: &[Stmt], level: usize) {
    if body.is_empty() {
        indent(out, level);
        out.push_str("pass\n");
    }
    for stmt in body {
        statement(out, stmt, level);
    }
}

fn statement(out: &mut String, stmt: &Stmt, level: usize) {
    indent(out, level);
    header(out, stmt);
    out.push('\n');
    match &stmt.kind {
        StmtKind::If { arms, otherwise } => {
            for (i, (condition, body)) in arms.iter().enumerate() {
                if i > 0 {
                    indent(out, level);
                    out.push_str("elif ");
                    expr(out, condition, 0);
                    out.push_str(":\n");
                }
                block(out, body, level + 1);
            }
            if let Some(body) = otherwise {
                indent(out, level);
                out.push_str("else:\n");
                block(out, body, level + 1);
            }
        }
        StmtKind::For { body, .. }
        | StmtKind::While { body, .. }
        | StmtKind::Call {
            body: Some(body), ..
        } => block(out, body, level + 1),
        _ => {}
    }
}

/// The first line of a statement, without indent or line end.
pub(crate) fn header(out: &mut String, stmt: &Stmt) {
    match &stmt.kind {
        StmtKind::Assign {
            name,
            index,
            op,
            value,
        } => {
            out.push_str(name);
            if let Some(index) = index {
                out.push('[');
                expr(out, index, 0);
                out.push(']');
            }
            out.push(' ');
            if let Some(op) = op {
                out.push_str(op.text());
            }
            out.push_str("= ");
            expr(out, value, 0);
        }
        StmtKind::If { arms, .. } => {
            out.push_str("if ");
            if let Some((condition, _)) = arms.first() {
                expr(out, condition, 0);
            }
            out.push(':');
        }
        StmtKind::For { var, list, .. } => {
            out.push_str("for ");
            out.push_str(var);
            out.push_str(" in ");
            expr(out, list, 0);
            out.push(':');
        }
        StmtKind::While { condition, .. } => {
            out.push_str("while ");
            expr(out, condition, 0);
            out.push(':');
        }
        StmtKind::Break => out.push_str("break"),
        StmtKind::Continue => out.push_str("continue"),
        StmtKind::Pass => out.push_str("pass"),
        StmtKind::Return(value) => {
            out.push_str("return");
            if let Some(value) = value {
                out.push(' ');
                expr(out, value, 0);
            }
        }
        StmtKind::Call { name, args, body } => {
            out.push_str(name);
            let holder = body.is_some() && args.is_empty() && widget(name).is_some_and(|w| w.holds);
            if !holder {
                arguments(out, args);
            }
            if body.is_some() {
                out.push(':');
            }
        }
    }
}

fn arguments(out: &mut String, args: &[Arg]) {
    out.push('(');
    for (i, arg) in args.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        if let Some(name) = &arg.name {
            out.push_str(name);
            out.push('=');
        }
        expr(out, &arg.value, 0);
    }
    out.push(')');
}

pub(crate) fn text(out: &mut String, value: &str) {
    out.push('"');
    for c in value.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Writes `e`, in brackets if it binds less tightly than `level`.
pub(crate) fn expr(out: &mut String, e: &Expr, level: u8) {
    let own = match &e.kind {
        ExprKind::Binary(op, ..) => op.level(),
        ExprKind::Unary(UnOp::Not, _) => 3,
        ExprKind::Unary(UnOp::Neg, _) => 7,
        ExprKind::Int(n) if *n < 0 => 7,
        _ => 8,
    };
    if own < level {
        out.push('(');
    }
    match &e.kind {
        ExprKind::Int(n) => {
            let _ = write!(out, "{n}");
        }
        ExprKind::Float(n) => {
            let _ = write!(out, "{n:?}");
        }
        ExprKind::Text(t) => text(out, t),
        ExprKind::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ExprKind::None => out.push_str("none"),
        ExprKind::Name(n) => out.push_str(n),
        ExprKind::List(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                expr(out, item, 0);
            }
            out.push(']');
        }
        ExprKind::Map(pairs) => {
            out.push('{');
            for (i, (key, value)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                expr(out, key, 0);
                out.push_str(": ");
                expr(out, value, 0);
            }
            out.push('}');
        }
        ExprKind::Unary(UnOp::Not, a) => {
            out.push_str("not ");
            expr(out, a, 3);
        }
        ExprKind::Unary(UnOp::Neg, a) => {
            out.push('-');
            expr(out, a, 7);
        }
        ExprKind::Binary(op, a, b) => {
            // Comparisons do not chain; the others group to the left.
            expr(out, a, own + u8::from(own == 4));
            out.push(' ');
            out.push_str(op.text());
            out.push(' ');
            expr(out, b, own + 1);
        }
        ExprKind::Index(a, index) => {
            expr(out, a, 8);
            out.push('[');
            expr(out, index, 0);
            out.push(']');
        }
        ExprKind::Call(name, args) => {
            out.push_str(name);
            arguments(out, args);
        }
    }
    if own < level {
        out.push(')');
    }
}
