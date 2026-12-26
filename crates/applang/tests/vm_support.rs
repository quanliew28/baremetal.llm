//! A builder of programs for the tests.
#![allow(dead_code, unused_imports)]

use std::rc::Rc;

use applang::builtins::HostCall;
use applang::program::{Const, Event, Function, Op, Program, Test, Use, MAX_STACK};
use applang::vm::{Entry, Host, Limits, Run, Trap, Vm};
use applang::Value;

pub use applang::program::Op as O;
pub use applang::widgets::Widget as W;

pub fn func(name: &str, params: u8, locals: u8, code: Vec<Op>) -> Function {
    let lines = (1..=code.len() as u32).collect();
    Function {
        name: name.into(),
        params,
        locals,
        stack: MAX_STACK as u16,
        code,
        lines,
    }
}

/// Function 0 is init, function 1 the view.
#[derive(Debug)]
pub struct Build(pub Program);

impl Default for Build {
    fn default() -> Self {
        Self::new()
    }
}

impl Build {
    pub fn new() -> Self {
        Self(Program {
            name: "t".into(),
            functions: vec![
                func("init", 0, 0, vec![O::None, O::Return]),
                func("view", 0, 8, vec![O::None, O::Return]),
            ],
            init: 0,
            view: 1,
            ..Program::default()
        })
    }
    pub fn uses(mut self, uses: &[Use]) -> Self {
        self.0.uses = uses.to_vec();
        self
    }
    pub fn states(mut self, names: &[&str]) -> Self {
        self.0.states = names.iter().map(|&n| n.into()).collect();
        self
    }
    pub fn int(&mut self, n: i64) -> Op {
        self.constant(Const::Int(n))
    }
    pub fn float(&mut self, n: f64) -> Op {
        self.constant(Const::Float(n))
    }
    pub fn text(&mut self, t: &str) -> Op {
        self.constant(Const::Text(t.into()))
    }
    fn constant(&mut self, c: Const) -> Op {
        let at = self.0.consts.iter().position(|x| *x == c);
        O::Const(at.unwrap_or_else(|| {
            self.0.consts.push(c);
            self.0.consts.len() - 1
        }) as u16)
    }
    /// Sets the code of init; `None; Return` is added.
    pub fn init(mut self, mut code: Vec<Op>) -> Self {
        code.extend([O::None, O::Return]);
        self.0.functions[0] = func("init", 0, 8, code);
        self
    }
    pub fn view(mut self, mut code: Vec<Op>) -> Self {
        code.extend([O::None, O::Return]);
        self.0.functions[1] = func("view", 0, 8, code);
        self
    }
    /// A function of its own; gives its index.
    pub fn function(&mut self, f: Function) -> u16 {
        self.0.functions.push(f);
        (self.0.functions.len() - 1) as u16
    }
    pub fn event(&mut self, name: &str, params: u8, mut code: Vec<Op>) -> u16 {
        code.extend([O::None, O::Return]);
        let f = self.function(func(name, params, 8, code));
        self.0.events.push(Event {
            name: name.into(),
            function: f,
        });
        (self.0.events.len() - 1) as u16
    }
    pub fn test(&mut self, name: &str, mut code: Vec<Op>) -> u16 {
        code.extend([O::None, O::Return]);
        let f = self.function(func(name, 0, 8, code));
        self.0.tests.push(Test {
            name: name.into(),
            function: f,
        });
        (self.0.tests.len() - 1) as u16
    }
    pub fn vm(self) -> Vm {
        self.vm_with(Limits::default())
    }
    pub fn vm_with(self, limits: Limits) -> Vm {
        let allowed = self.0.uses.clone();
        Vm::new(Rc::new(self.0), &allowed, limits).expect("a good program")
    }
}

#[derive(Debug, Default)]
pub struct TestHost {
    pub calls: Vec<(HostCall, Vec<Value>)>,
    pub answer: Option<Result<Value, String>>,
}

impl Host for TestHost {
    fn call(&mut self, call: HostCall, args: &[Value]) -> Result<Value, String> {
        self.calls.push((call, args.to_vec()));
        self.answer.clone().unwrap_or(Ok(Value::Int(7)))
    }
}

pub fn finish(vm: &mut Vm, host: &mut dyn Host) -> Run {
    loop {
        match vm.run(20_000, host) {
            Run::Paused => {}
            done => return done,
        }
    }
}

pub fn go(vm: &mut Vm, entry: Entry) -> Run {
    vm.start(entry, Value::None);
    finish(vm, &mut TestHost::default())
}

pub fn trapped(run: Run) -> Trap {
    match run {
        Run::Trapped(trap) => trap,
        other => panic!("not trapped: {other:?}"),
    }
}

/// Runs `code` as init with one state and gives what it stored there.
pub fn eval(build: Build, mut code: Vec<Op>) -> Result<Value, applang::vm::Fault> {
    code.push(O::StoreState(0));
    let mut vm = build.states(&["r"]).init(code).vm();
    match go(&mut vm, Entry::Init) {
        Run::Done => Ok(vm.state("r").unwrap().clone()),
        other => Err(trapped(other).fault),
    }
}
