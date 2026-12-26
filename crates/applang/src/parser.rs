//! Tokens to a syntax tree.
//!
//! A fault ends the top-level block it is in; reading goes on with the next.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::ast::*;
use crate::diagnostic::{Diagnostic, Kind};
use crate::lexer::{lex, Fault, Line, Tok, Token};
use crate::program::{MAX_SOURCE_BYTES, USES};

/// The most faults kept before they are sorted and cut.
pub(crate) const MAX_KEPT: usize = 64;

/// What could be read of a source.
#[derive(Clone, Debug, Default)]
pub struct Parsed {
    pub app: App,
    pub diagnostics: Vec<Diagnostic>,
    /// Names declared by blocks that could not be read, and `view`.
    pub broken: Vec<String>,
}

/// The diagnostic of a fault, with its line of `source`.
pub(crate) fn diagnostic(lines: &[&str], fault: Fault) -> Diagnostic {
    let text = usize::try_from(fault.line)
        .ok()
        .and_then(|n| n.checked_sub(1))
        .and_then(|n| lines.get(n))
        .map_or("", |l| l.trim());
    Diagnostic {
        line: fault.line,
        column: fault.column,
        kind: fault.kind,
        message: fault.message,
        source: text.chars().take(160).collect(),
        hint: fault.hint,
    }
}

fn fault(at: At, kind: Kind, message: impl Into<String>, hint: impl Into<String>) -> Fault {
    let hint = hint.into();
    Fault {
        line: at.line,
        column: at.column,
        kind,
        message: message.into(),
        hint: (!hint.is_empty()).then_some(hint),
    }
}

/// Reads a whole source.
pub fn parse(source: &str) -> Parsed {
    let mut parser = Parser::default();
    if source.len() > MAX_SOURCE_BYTES {
        let at = At { line: 1, column: 1 };
        let large = fault(
            at,
            Kind::TooLarge,
            "the program is longer than 64 KiB",
            "write a shorter program",
        );
        parser.out.diagnostics.push(diagnostic(&[], large));
        return parser.out;
    }
    let text: Vec<&str> = source.lines().collect();
    let lines = lex(source);
    let mut start = 0;
    let mut first = true;
    while let Some(line) = lines.get(start) {
        let mut end = start + 1;
        while lines.get(end).is_some_and(|l| !l.indent.is_empty()) {
            end += 1;
        }
        let chunk = lines.get(start..end).unwrap_or(&[]);
        if let Err(found) = parser.top(line, chunk, first) {
            parser.note_broken(line);
            parser.report(&text, found);
        }
        first = false;
        start = end;
    }
    if first {
        let at = At { line: 1, column: 1 };
        let empty = fault(
            at,
            Kind::Syntax,
            "the program is empty",
            "begin with: app \"Name\"",
        );
        parser.report(&text, empty);
    }
    parser.finish(&text);
    parser.out
}

#[derive(Default)]
struct Parser {
    out: Parsed,
    named: bool,
    /// Blocks headed `name(...):` that may be handlers without their `on`.
    bare: Vec<Func>,
}

/// The tokens of one line.
struct Cursor<'a> {
    tokens: &'a [Token],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(line: &'a Line<'_>) -> Result<Self, Fault> {
        match &line.fault {
            Some(found) => Err(found.clone()),
            None => Ok(Self {
                tokens: &line.tokens,
                pos: 0,
            }),
        }
    }
    fn peek(&self) -> Option<&'a Tok> {
        self.tokens.get(self.pos).map(|t| &t.tok)
    }
    fn second(&self) -> Option<&'a Tok> {
        self.tokens.get(self.pos + 1).map(|t| &t.tok)
    }
    /// The place of the next token, or just after the last.
    fn at(&self) -> At {
        self.tokens.get(self.pos).map_or_else(
            || {
                self.tokens.last().map_or_else(At::default, |t| At {
                    line: t.line,
                    column: t.column.saturating_add(1),
                })
            },
            |t| At {
                line: t.line,
                column: t.column,
            },
        )
    }
    fn next(&mut self) -> Option<&'a Tok> {
        let tok = self.peek();
        self.pos += usize::from(tok.is_some());
        tok
    }
    fn is(&self, mark: &str) -> bool {
        matches!(self.peek(), Some(Tok::Mark(m)) if *m == mark)
    }
    fn word(&self) -> Option<&'a str> {
        match self.peek() {
            Some(Tok::Name(n)) => Some(n),
            _ => None,
        }
    }
    fn eat(&mut self, mark: &str) -> bool {
        let found = self.is(mark);
        self.pos += usize::from(found);
        found
    }
    fn eat_word(&mut self, word: &str) -> bool {
        let found = self.word() == Some(word);
        self.pos += usize::from(found);
        found
    }
    fn expect(&mut self, mark: &str, hint: &str) -> Result<(), Fault> {
        if self.eat(mark) {
            return Ok(());
        }
        Err(fault(
            self.at(),
            Kind::Syntax,
            format!("`{mark}` is missing"),
            hint,
        ))
    }
    fn name(&mut self, what: &str) -> Result<String, Fault> {
        let at = self.at();
        match self.next() {
            Some(Tok::Name(n)) if is_name(n) => Ok(n.clone()),
            Some(Tok::Name(n)) => Err(fault(
                at,
                Kind::Syntax,
                format!("`{n}` is a word of the language"),
                format!("choose another {what}"),
            )),
            _ => Err(fault(at, Kind::Syntax, format!("a {what} is missing"), "")),
        }
    }
    fn end(&self) -> Result<(), Fault> {
        if self.peek().is_none() {
            return Ok(());
        }
        let hint = match self.peek() {
            Some(Tok::Mark(".")) => "there are no methods; write append(list, item), len(text)",
            _ => "write one statement on each line",
        };
        Err(fault(
            self.at(),
            Kind::Syntax,
            "more follows where the line should end",
            hint,
        ))
    }
    /// The `:` that ends the head of a block.
    fn colon(&mut self) -> Result<(), Fault> {
        self.expect(":", "end this line with `:`")?;
        if self.peek().is_none() {
            return Ok(());
        }
        Err(fault(
            self.at(),
            Kind::Syntax,
            "the block must begin on the next line",
            "move what follows `:` to the next line and indent it",
        ))
    }

    fn expr(&mut self) -> Result<Expr, Fault> {
        self.binary(1)
    }

    fn make(at: At, kind: ExprKind) -> Result<Expr, Fault> {
        Expr::new(kind, at).ok_or_else(|| {
            fault(
                at,
                Kind::TooLarge,
                "the expression is too long",
                "split it into several lines",
            )
        })
    }

    fn operator(&self) -> Option<BinOp> {
        let text = match self.peek()? {
            Tok::Mark(m) => m,
            Tok::Name(n) => n.as_str(),
            _ => return None,
        };
        use BinOp::*;
        [Or, And, Eq, Ne, Lt, Le, Gt, Ge, In, Add, Sub, Mul, Div, Mod]
            .into_iter()
            .find(|op| op.text() == text)
    }

    /// Operators of `level` and tighter.
    fn binary(&mut self, level: u8) -> Result<Expr, Fault> {
        if level == 3 {
            return self.negation();
        }
        if level > 6 {
            return self.unary();
        }
        let mut left = self.binary(level + 1)?;
        while let Some(op) = self.operator().filter(|op| op.level() == level) {
            let at = self.at();
            self.pos += 1;
            let right = self.binary(level + 1)?;
            left = Self::make(at, ExprKind::Binary(op, Box::new(left), Box::new(right)))?;
            if level == 4 && (self.operator().is_some_and(|op| op.level() == 4)) {
                return Err(fault(
                    self.at(),
                    Kind::Syntax,
                    "comparisons cannot be chained",
                    "join two comparisons with `and`",
                ));
            }
        }
        if level == 4 && self.word() == Some("not") {
            return Err(fault(
                self.at(),
                Kind::Syntax,
                "`not` cannot follow a value",
                "write: not (item in list)",
            ));
        }
        Ok(left)
    }

    fn negation(&mut self) -> Result<Expr, Fault> {
        let mut prefixes = Vec::new();
        let mut bang = None;
        loop {
            let at = self.at();
            if self.eat("!") {
                bang = Some(at);
            } else if !self.eat_word("not") {
                break;
            }
            prefixes.push(at);
        }
        let start = self.pos;
        let mut value = self.binary(4)?;
        if let (Some(at), ExprKind::Binary(..)) = (bang, &value.kind) {
            // Elsewhere `!` takes only what stands right after it.
            if !self.bracketed(start) {
                return Err(fault(
                    at,
                    Kind::Syntax,
                    "`!` before a comparison or sum can be read two ways",
                    "write: not (a == b)",
                ));
            }
        }
        for at in prefixes.into_iter().rev() {
            value = Self::make(at, ExprKind::Unary(UnOp::Not, Box::new(value)))?;
        }
        Ok(value)
    }

    /// Whether one pair of brackets holds all from `start` to here.
    fn bracketed(&self, start: usize) -> bool {
        let mut depth = 0usize;
        let read = self.tokens.get(start..self.pos).unwrap_or(&[]);
        for (i, token) in read.iter().enumerate() {
            match token.tok {
                Tok::Mark("(" | "[" | "{") => depth += 1,
                Tok::Mark(")" | "]" | "}") => depth = depth.saturating_sub(1),
                _ => {}
            }
            if depth == 0 {
                return i + 1 == read.len() && matches!(token.tok, Tok::Mark(")"));
            }
        }
        false
    }

    fn unary(&mut self) -> Result<Expr, Fault> {
        let mut minuses = Vec::new();
        loop {
            let at = self.at();
            if !self.eat("-") {
                break;
            }
            minuses.push(at);
        }
        let mut value = match self.peek() {
            Some(Tok::Int(n)) if *n == 1 << 63 && !minuses.is_empty() => {
                self.pos += 1;
                let at = minuses.pop().unwrap_or_default();
                Self::make(at, ExprKind::Int(i64::MIN))?
            }
            _ => self.postfix()?,
        };
        for at in minuses.into_iter().rev() {
            value = Self::make(at, ExprKind::Unary(UnOp::Neg, Box::new(value)))?;
        }
        Ok(value)
    }

    fn postfix(&mut self) -> Result<Expr, Fault> {
        let mut value = self.primary()?;
        loop {
            let at = self.at();
            if self.eat("[") {
                let index = self.expr()?;
                self.expect("]", "close the `[`")?;
                value = Self::make(at, ExprKind::Index(Box::new(value), Box::new(index)))?;
            } else if self.is(".") {
                return Err(fault(
                    at,
                    Kind::Syntax,
                    "there are no methods or fields",
                    "write append(list, item), len(text), item[\"key\"]",
                ));
            } else {
                return Ok(value);
            }
        }
    }

    /// The arguments after a `(`, and the `)`.
    fn args(&mut self) -> Result<Vec<Arg>, Fault> {
        let mut args = Vec::new();
        while !self.eat(")") {
            let mut name = None;
            if let (Some(word), Some(Tok::Mark("="))) = (self.word(), self.second()) {
                name = Some(word.to_string());
                self.pos += 2;
            }
            let value = self.expr()?;
            args.push(Arg { name, value });
            if !self.eat(",") {
                self.expect(")", "separate with `,` and close the `(`")?;
                break;
            }
        }
        Ok(args)
    }

    fn primary(&mut self) -> Result<Expr, Fault> {
        let at = self.at();
        let missing = || {
            fault(
                at,
                Kind::Syntax,
                "a value is missing here",
                "write a number, a \"text\", a name or a list",
            )
        };
        let kind = match self.next().ok_or_else(missing)? {
            Tok::Int(n) => ExprKind::Int(i64::try_from(*n).map_err(|_| {
                fault(
                    at,
                    Kind::TooLarge,
                    "this number is too large",
                    "use a smaller number",
                )
            })?),
            Tok::Float(n) => ExprKind::Float(*n),
            Tok::Text(t) => ExprKind::Text(t.clone()),
            Tok::Name(n) => match n.as_str() {
                "true" | "True" => ExprKind::Bool(true),
                "false" | "False" => ExprKind::Bool(false),
                "none" | "None" => ExprKind::None,
                n if !is_name(n) => return Err(missing()),
                n => {
                    if self.eat("(") {
                        ExprKind::Call(n.to_string(), self.args()?)
                    } else {
                        ExprKind::Name(n.to_string())
                    }
                }
            },
            Tok::Mark("(") => {
                let inner = self.expr()?;
                self.expect(")", "close the `(`")?;
                return Ok(inner);
            }
            Tok::Mark("[") => {
                let mut items = Vec::new();
                while !self.eat("]") {
                    items.push(self.expr()?);
                    if !self.eat(",") {
                        self.expect("]", "separate with `,` and close the `[`")?;
                        break;
                    }
                }
                ExprKind::List(items)
            }
            Tok::Mark("{") => {
                let mut pairs = Vec::new();
                while !self.eat("}") {
                    let key = self.expr()?;
                    self.expect(":", "write a map as {\"key\": value}")?;
                    pairs.push((key, self.expr()?));
                    if !self.eat(",") {
                        self.expect("}", "separate with `,` and close the `{`")?;
                        break;
                    }
                }
                ExprKind::Map(pairs)
            }
            Tok::Mark(_) => return Err(missing()),
        };
        Self::make(at, kind)
    }

    /// A statement that is all on this line.
    fn simple(&mut self) -> Result<StmtKind, Fault> {
        let at = self.at();
        let kind = match self.word() {
            Some("break") => {
                self.pos += 1;
                StmtKind::Break
            }
            Some("continue") => {
                self.pos += 1;
                StmtKind::Continue
            }
            Some("pass") => {
                self.pos += 1;
                StmtKind::Pass
            }
            Some("return") => {
                self.pos += 1;
                StmtKind::Return(match self.peek() {
                    Some(_) => Some(self.expr()?),
                    None => None,
                })
            }
            Some("fn" | "def" | "function") => {
                return Err(fault(
                    at,
                    Kind::Syntax,
                    "a function cannot be inside a block",
                    "start the `fn` line without indent",
                ))
            }
            Some("else" | "elif") => {
                return Err(fault(
                    at,
                    Kind::Syntax,
                    "there is no `if` for this",
                    "give it the same indent as its `if`",
                ))
            }
            Some(n) if is_name(n) => self.named(n.to_string())?,
            _ => {
                return Err(fault(
                    at,
                    Kind::Syntax,
                    "this is not a statement",
                    "write `name = value`, a call, `if`, `for` or `while`",
                ))
            }
        };
        Ok(kind)
    }

    /// An assignment or a call.
    fn named(&mut self, name: String) -> Result<StmtKind, Fault> {
        self.pos += 1;
        if self.eat("(") {
            let mut args = self.args()?;
            if let Some(info) = widget(&name) {
                normalize(info, &mut args);
            }
            return Ok(StmtKind::Call {
                name,
                args,
                body: None,
            });
        }
        let mut index = None;
        if self.eat("[") {
            index = Some(self.expr()?);
            self.expect("]", "close the `[`")?;
            if self.is("[") {
                return Err(fault(
                    self.at(),
                    Kind::Syntax,
                    "only one `[...]` can be assigned to",
                    "take the inner list into a name, change it and put it back",
                ));
            }
        }
        let ops = [
            ("=", None),
            ("+=", Some(BinOp::Add)),
            ("-=", Some(BinOp::Sub)),
            ("*=", Some(BinOp::Mul)),
            ("/=", Some(BinOp::Div)),
        ];
        if let Some((_, op)) = ops.into_iter().find(|(m, _)| self.eat(m)) {
            let value = self.expr()?;
            return Ok(StmtKind::Assign {
                name,
                index,
                op,
                value,
            });
        }
        if index.is_none()
            && (self.peek().is_none() || self.is(":"))
            && widget(&name).is_some_and(|w| w.holds || w.params.is_empty())
        {
            return Ok(StmtKind::Call {
                name,
                args: Vec::new(),
                body: None,
            });
        }
        if self.is(".") {
            return Err(fault(
                self.at(),
                Kind::Syntax,
                "there are no methods or fields",
                "write list = append(list, item), len(text), map[\"key\"]",
            ));
        }
        Err(fault(
            self.at(),
            Kind::Syntax,
            format!("`{name}` alone does nothing"),
            format!("write `{name} = value` or call it: {name}()"),
        ))
    }

    /// `name` or `name(a, b)`, then `:`.
    fn signature(&mut self) -> Result<(String, Vec<String>), Fault> {
        let name = self.name("name")?;
        let mut params = Vec::new();
        if self.eat("(") {
            while !self.eat(")") {
                params.push(self.name("parameter name")?);
                if !self.eat(",") {
                    self.expect(")", "separate with `,` and close the `(`")?;
                    break;
                }
            }
        }
        self.colon()?;
        Ok((name, params))
    }
}

/// Reads the block under a head whose indent is `parent`.
fn block(
    lines: &[Line<'_>],
    pos: &mut usize,
    head: At,
    parent: &str,
    depth: usize,
) -> Result<Block, Fault> {
    let inner = match lines.get(*pos) {
        Some(line) if line.indent.len() > parent.len() && line.indent.starts_with(parent) => {
            line.indent
        }
        _ => {
            return Err(fault(
                head,
                Kind::Indent,
                "the block under this line is empty",
                "indent the lines that belong to it, or write `pass`",
            ))
        }
    };
    if depth > MAX_BLOCK_DEPTH {
        return Err(fault(
            head,
            Kind::TooLarge,
            "blocks are nested too deep",
            "move a part into a function",
        ));
    }
    let mut out = Block::new();
    while let Some(line) = lines.get(*pos) {
        if line.indent != inner {
            if parent.starts_with(line.indent) {
                break;
            }
            let at = At {
                line: line.number,
                column: 1,
            };
            return Err(fault(
                at,
                Kind::Indent,
                "the indent of this line matches no block",
                "indent it like the lines above, all with spaces or all with tabs",
            ));
        }
        *pos += 1;
        out.push(statement(lines, pos, line, depth)?);
    }
    Ok(out)
}

fn statement(
    lines: &[Line<'_>],
    pos: &mut usize,
    line: &Line<'_>,
    depth: usize,
) -> Result<Stmt, Fault> {
    let mut cursor = Cursor::new(line)?;
    let at = cursor.at();
    let indent = line.indent;
    let kind = if cursor.eat_word("if") {
        let mut arms = Vec::new();
        let mut otherwise = None;
        let condition = cursor.expr()?;
        cursor.colon()?;
        arms.push((condition, block(lines, pos, at, indent, depth + 1)?));
        while let Some(line) = lines.get(*pos).filter(|l| l.indent == indent) {
            let word = match line.tokens.first().map(|t| &t.tok) {
                Some(Tok::Name(n)) if n == "elif" || n == "else" => n,
                _ => break,
            };
            *pos += 1;
            let mut cursor = Cursor::new(line)?;
            let at = cursor.at();
            cursor.pos += 1;
            if word == "elif" {
                let condition = cursor.expr()?;
                cursor.colon()?;
                arms.push((condition, block(lines, pos, at, indent, depth + 1)?));
            } else {
                if cursor.word() == Some("if") {
                    return Err(fault(
                        at,
                        Kind::Syntax,
                        "`else if` is not known",
                        "write `elif`",
                    ));
                }
                cursor.colon()?;
                otherwise = Some(block(lines, pos, at, indent, depth + 1)?);
                break;
            }
        }
        StmtKind::If { arms, otherwise }
    } else if cursor.eat_word("while") {
        let condition = cursor.expr()?;
        cursor.colon()?;
        StmtKind::While {
            condition,
            body: block(lines, pos, at, indent, depth + 1)?,
        }
    } else if cursor.eat_word("for") {
        let var = cursor.name("name for the items")?;
        if !cursor.eat_word("in") {
            return Err(fault(
                cursor.at(),
                Kind::Syntax,
                "`in` is missing",
                "write: for item in list:",
            ));
        }
        let list = cursor.expr()?;
        cursor.colon()?;
        StmtKind::For {
            var,
            list,
            body: block(lines, pos, at, indent, depth + 1)?,
        }
    } else {
        let mut kind = cursor.simple()?;
        match &mut kind {
            StmtKind::Call { body, .. } if cursor.is(":") => {
                cursor.colon()?;
                *body = Some(block(lines, pos, at, indent, depth + 1)?);
            }
            _ => cursor.end()?,
        }
        kind
    };
    Ok(Stmt { kind, at })
}

/// A widget line, or one statement without a block of its own. A widget that
/// holds others gets an empty block.
pub(crate) fn parse_line(line: &Line<'_>) -> Result<Stmt, Fault> {
    let mut cursor = Cursor::new(line)?;
    let at = cursor.at();
    let mut kind = cursor.simple()?;
    if let StmtKind::Call { name, body, .. } = &mut kind {
        if widget(name).is_some_and(|w| w.holds) {
            cursor.eat(":");
            *body = Some(alloc::vec![Stmt {
                kind: StmtKind::Pass,
                at
            }]);
        }
    }
    cursor.end()?;
    Ok(Stmt { kind, at })
}

/// An expression that is all of `line` from its token `from`.
pub(crate) fn parse_value(line: &Line<'_>, from: usize) -> Result<Expr, Fault> {
    let mut cursor = Cursor::new(line)?;
    cursor.pos = from;
    let value = cursor.expr()?;
    cursor.end()?;
    Ok(value)
}

/// A function or handler headed by `line` from its token `from`, with the
/// lines under it.
pub(crate) fn parse_function(
    line: &Line<'_>,
    from: usize,
    body: &[Line<'_>],
) -> Result<Func, Fault> {
    let mut cursor = Cursor::new(line)?;
    cursor.pos = from;
    let at = cursor.at();
    let mut tokens = cursor.tokens.to_vec();
    if !matches!(
        tokens.last(),
        Some(Token {
            tok: Tok::Mark(":"),
            ..
        })
    ) {
        tokens.push(Token {
            tok: Tok::Mark(":"),
            line: at.line,
            column: at.column,
        });
    }
    let mut cursor = Cursor {
        tokens: &tokens,
        pos: from,
    };
    let (name, params) = cursor.signature()?;
    let mut pos = 0;
    let body_block = block(body, &mut pos, at, line.indent, 1)?;
    if let Some(extra) = body.get(pos) {
        let at = At {
            line: extra.number,
            column: 1,
        };
        return Err(fault(
            at,
            Kind::Indent,
            "this line is not inside the block",
            "indent it",
        ));
    }
    Ok(Func {
        name,
        params,
        body: body_block,
        at,
    })
}

impl Parser {
    fn report(&mut self, text: &[&str], found: Fault) {
        if self.out.diagnostics.len() < MAX_KEPT {
            self.out.diagnostics.push(diagnostic(text, found));
        }
    }

    /// Remembers what a block that could not be read would have declared.
    fn note_broken(&mut self, line: &Line<'_>) {
        let words = line.tokens.iter().map_while(|t| match &t.tok {
            Tok::Name(n) => Some(n),
            _ => None,
        });
        for word in words.take(2) {
            if self.out.broken.len() < MAX_KEPT {
                self.out.broken.push(word.clone());
            }
        }
    }

    fn top(&mut self, line: &Line<'_>, chunk: &[Line<'_>], first: bool) -> Result<(), Fault> {
        let at = At {
            line: line.number,
            column: 1,
        };
        if !line.indent.is_empty() {
            return Err(fault(
                at,
                Kind::Indent,
                "this line is indented but no block is open",
                "start it without indent",
            ));
        }
        let mut cursor = Cursor::new(line)?;
        let word = cursor.word().unwrap_or("");
        let second = cursor.second();
        let declares = matches!(second, Some(Tok::Name(_)));
        if first && word != "app" {
            let missing = fault(
                at,
                Kind::Syntax,
                "the first line must name the app",
                "begin with: app \"Name\"",
            );
            let text = [""];
            let mut found = diagnostic(&text, missing);
            found.line = at.line;
            self.out.diagnostics.push(found);
            self.named = true;
        }
        let mut pos = 1;
        match word {
            "app" => {
                cursor.pos += 1;
                if self.named {
                    return Err(fault(
                        at,
                        Kind::Duplicate,
                        "the app is named twice",
                        "keep only the first `app` line",
                    ));
                }
                self.named = true;
                match cursor.next() {
                    Some(Tok::Text(name)) if !name.is_empty() => self.out.app.name = name.clone(),
                    _ => {
                        return Err(fault(
                            at,
                            Kind::Syntax,
                            "the app has no name",
                            "write: app \"Name\"",
                        ))
                    }
                }
                cursor.end()?;
            }
            "uses" => {
                cursor.pos += 1;
                loop {
                    let at = cursor.at();
                    let name = cursor.name("permission")?;
                    let Some((_, wanted)) = USES.iter().find(|(n, _)| *n == name) else {
                        return Err(fault(
                            at,
                            Kind::UnknownName,
                            format!("`{name}` cannot be asked for"),
                            "choose from: time, telemetry, storage, ai, network",
                        ));
                    };
                    if self.out.app.uses.iter().any(|(u, _)| u == wanted) {
                        return Err(fault(
                            at,
                            Kind::Duplicate,
                            format!("`{name}` is asked for twice"),
                            "name it once",
                        ));
                    }
                    self.out.app.uses.push((*wanted, at));
                    if !cursor.eat(",") {
                        break;
                    }
                }
                cursor.end()?;
            }
            "state" if declares => {
                cursor.pos += 1;
                let at = cursor.at();
                let name = cursor.name("state name")?;
                cursor.expect("=", "write: state name = value")?;
                let value = cursor.expr()?;
                cursor.end()?;
                self.out.app.states.push(State { name, value, at });
            }
            "view" => {
                cursor.pos += 1;
                if cursor.eat("(") {
                    cursor.expect(")", "write: view:")?;
                }
                cursor.colon()?;
                if self.out.app.view.is_some() {
                    return Err(fault(
                        at,
                        Kind::Duplicate,
                        "there are two `view:` blocks",
                        "put all widgets in one",
                    ));
                }
                let body = block(chunk, &mut pos, at, "", 1)?;
                self.out.app.view = Some(View { body, at });
            }
            "test" if matches!(second, Some(Tok::Text(_))) => {
                cursor.pos += 1;
                let name = match cursor.next() {
                    Some(Tok::Text(name)) => name.clone(),
                    _ => String::new(),
                };
                cursor.colon()?;
                let body = block(chunk, &mut pos, at, "", 1)?;
                self.out.app.tests.push(TestBlock { name, body, at });
            }
            "on" | "fn" | "def" | "function" if declares => {
                cursor.pos += 1;
                let (name, params) = cursor.signature()?;
                let body = block(chunk, &mut pos, at, "", 1)?;
                let list = if word == "on" {
                    &mut self.out.app.handlers
                } else {
                    &mut self.out.app.functions
                };
                list.push(Func {
                    name,
                    params,
                    body,
                    at,
                });
            }
            _ if is_name(word)
                && matches!(second, Some(Tok::Mark("(" | ":")))
                && matches!(line.tokens.last(), Some(t) if t.tok == Tok::Mark(":")) =>
            {
                let (name, params) = cursor.signature()?;
                let body = block(chunk, &mut pos, at, "", 1)?;
                self.bare.push(Func {
                    name,
                    params,
                    body,
                    at,
                });
            }
            _ => {
                return Err(fault(
                    at,
                    Kind::Syntax,
                    "this cannot stand without indent",
                    "only app, uses, state, fn, view:, on and test begin a line; indent the rest",
                ))
            }
        }
        if let Some(extra) = chunk.get(pos) {
            let at = At {
                line: extra.number,
                column: 1,
            };
            return Err(fault(
                at,
                Kind::Indent,
                "this line is indented but no block is open",
                "start it without indent, or end the line above with `:`",
            ));
        }
        Ok(())
    }

    /// Takes the headed blocks without `on` that the view uses as handlers.
    fn finish(&mut self, text: &[&str]) {
        let mut named = Vec::new();
        if let Some(view) = &self.out.app.view {
            handlers_named(&view.body, &mut named);
        }
        let used: Vec<String> = named.into_iter().map(String::from).collect();
        for func in core::mem::take(&mut self.bare) {
            if SYSTEM_EVENTS.contains(&func.name.as_str()) || used.contains(&func.name) {
                self.out.app.handlers.push(func);
            } else {
                let found = fault(
                    func.at,
                    Kind::Syntax,
                    format!("`{}` is neither a handler nor a function", func.name),
                    format!("write `on {0}():` or `fn {0}():`", func.name),
                );
                self.out.broken.push(func.name.clone());
                self.report(text, found);
            }
        }
        self.out.app.handlers.sort_by_key(|h| h.at.line);
    }
}

/// The names the widgets of `block` give as handlers.
fn handlers_named<'a>(block: &'a [Stmt], out: &mut Vec<&'a str>) {
    for stmt in block {
        match &stmt.kind {
            StmtKind::If { arms, otherwise } => {
                for (_, body) in arms {
                    handlers_named(body, out);
                }
                if let Some(body) = otherwise {
                    handlers_named(body, out);
                }
            }
            StmtKind::For { body, .. } | StmtKind::While { body, .. } => handlers_named(body, out),
            StmtKind::Call { name, args, body } => {
                if let Some(info) = widget(name) {
                    for (param, arg) in info.params.iter().zip(args) {
                        use crate::widgets::Param;
                        if matches!(param, Param::Handler | Param::OptionalHandler) {
                            if let ExprKind::Name(n) = &arg.value.kind {
                                out.push(n);
                            }
                        }
                    }
                }
                if let Some(body) = body {
                    handlers_named(body, out);
                }
            }
            _ => {}
        }
    }
}
