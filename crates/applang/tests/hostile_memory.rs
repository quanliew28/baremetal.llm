//! What a program can make the machine hold, counted at the allocator, and
//! how long one slice can take.
mod vm_support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::rc::Rc;
use std::time::{Duration, Instant};

use applang::builtins::Builtin;
use applang::program::Op;
use applang::vm::{Entry, Fault, Limits, Run, Vm};
use applang::Value;
use vm_support::*;

thread_local! {
    /// Bytes this thread holds, and the most it held.
    static HELD: Cell<(isize, isize)> = const { Cell::new((0, 0)) };
}

struct Counting;

fn count(change: isize) {
    let _ = HELD.try_with(|held| {
        let (now, most) = held.get();
        let now = now + change;
        held.set((now, most.max(now)));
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

fn held() -> isize {
    HELD.get().0
}

const MEMORY: usize = 1 << 20;

/// A loop for ever around `body`, after `before`.
fn forever(before: Vec<Op>, body: Vec<Op>) -> Vec<Op> {
    let mut code = before;
    let top = code.len() as u16;
    code.extend(body);
    code.push(O::Jump(top));
    code
}

/// Each bomb and how it must end.
fn bombs() -> Vec<(&'static str, Build, Fault)> {
    let mut all = Vec::new();
    let mut add = |name, fault, make: &dyn Fn(&mut Build) -> Vec<Op>| {
        let mut b = Build::new().states(&["a", "b"]);
        let code = make(&mut b);
        b.event("go", 0, code);
        all.push((name, b, fault));
    };
    let memory = Fault::OutOfMemory;
    let double = |first: Op| {
        forever(
            vec![first, O::StoreState(0)],
            vec![O::LoadState(0), O::Dup, O::Add, O::StoreState(0)],
        )
    };
    add("doubling text", memory.clone(), &|b| {
        double(b.text("xxxxxxxx"))
    });
    add("doubling list", memory.clone(), &|_| {
        let mut code = double(O::Int(0));
        code.insert(1, O::List(1));
        *code.last_mut().unwrap() = O::Jump(3);
        code
    });
    // Many long texts, each of its own.
    add("kept texts", memory.clone(), &|b| {
        let long = b.text(&"y".repeat(20_000));
        forever(
            vec![O::List(0), O::StoreState(0)],
            vec![
                O::LoadState(0),
                long,
                long,
                O::Add,
                O::Builtin(Builtin::Append, 2),
                O::StoreState(0),
            ],
        )
    });
    // Each round keeps the list before: a chain of copies.
    add("kept lists", Fault::TooDeep, &|_| {
        forever(
            vec![O::List(0), O::StoreState(0)],
            vec![
                O::LoadState(0),
                O::LoadState(0),
                O::Builtin(Builtin::Append, 2),
                O::StoreState(0),
            ],
        )
    });
    add("many lists", memory.clone(), &|_| {
        forever(
            vec![O::List(0), O::StoreState(0)],
            vec![
                O::LoadState(0),
                O::Int(2000),
                O::Builtin(Builtin::Range, 1),
                O::Builtin(Builtin::Append, 2),
                O::StoreState(0),
            ],
        )
    });
    add("split", memory.clone(), &|b| {
        let long = b.text(&"z ".repeat(2000));
        forever(
            vec![O::List(0), O::StoreState(0)],
            vec![
                O::LoadState(0),
                long,
                O::Builtin(Builtin::Split, 1),
                O::Builtin(Builtin::Append, 2),
                O::StoreState(0),
            ],
        )
    });
    add("growing map", memory.clone(), &|b| {
        let long = b.text(&"k".repeat(1000));
        forever(
            vec![O::Map(0), O::StoreState(0), O::Int(0), O::StoreLocal(0)],
            vec![
                O::LoadState(0),
                O::LoadLocal(0),
                O::Builtin(Builtin::Str, 1),
                long,
                O::Add,
                O::Int(1),
                O::SetIndex,
                O::StoreState(0),
                O::LoadLocal(0),
                O::Int(1),
                O::Add,
                O::StoreLocal(0),
            ],
        )
    });
    // a = [a, a] thirty times: small to hold, a thousand million to walk.
    let shared = |then: Vec<Op>| {
        let mut code = vec![O::Int(1), O::StoreState(0), O::Int(2), O::StoreState(1)];
        for _ in 0..30 {
            for state in 0..2 {
                code.extend([
                    O::LoadState(state),
                    O::LoadState(state),
                    O::List(2),
                    O::StoreState(state),
                ]);
            }
        }
        forever(code, then)
    };
    add("showing shared lists", memory.clone(), &|_| {
        shared(vec![O::LoadState(0), O::Builtin(Builtin::Str, 1), O::Pop])
    });
    add("joining shared lists", memory, &|_| {
        shared(vec![O::LoadState(0), O::Builtin(Builtin::Join, 1), O::Pop])
    });
    add("comparing shared lists", Fault::OutOfFuel, &|_| {
        // The same shape, made twice, so that nothing is shared between them.
        let mut code = shared(vec![]);
        code.pop();
        code.extend([O::Int(1), O::StoreState(1)]);
        for _ in 0..30 {
            code.extend([
                O::LoadState(1),
                O::LoadState(1),
                O::List(2),
                O::StoreState(1),
            ]);
        }
        code.extend([O::LoadState(0), O::LoadState(1), O::Eq, O::Pop]);
        code
    });
    all
}

/// Runs the event, giving the longest slice.
fn timed(vm: &mut Vm) -> (Run, Duration) {
    let mut host = TestHost::default();
    let mut longest = Duration::ZERO;
    vm.start(Entry::Event(0), Value::None);
    loop {
        let start = Instant::now();
        let run = vm.run(20_000, &mut host);
        longest = longest.max(start.elapsed());
        if run != Run::Paused {
            return (run, longest);
        }
    }
}

#[test]
fn bombs_end_within_the_memory_and_give_it_all_back() {
    for (name, build, fault) in bombs() {
        let program = Rc::new(build.0);
        let limits = Limits {
            memory: MEMORY,
            ..Limits::default()
        };
        let outside = held();
        let mut vm = Vm::new(program.clone(), &[], limits).unwrap();
        HELD.set((held(), held()));
        let start = held();
        let (run, longest) = timed(&mut vm);
        let most = (HELD.get().1 - start) as usize;
        assert_eq!(trapped(run).fault, fault, "{name}");
        let (now, counted) = vm.memory();
        assert!(counted <= MEMORY, "{name}: {counted}");
        assert!(now <= MEMORY, "{name}: {now}");
        // What is really held: the values within the limit, and beside them
        // what counting them takes and a text being made.
        assert!(most <= 2 * MEMORY, "{name}: {most} bytes");
        drop(vm);
        assert_eq!(held(), outside, "{name}");
        println!("{name}: {most} bytes at most, longest slice {longest:?}");
        let most_time = if cfg!(debug_assertions) { 1000 } else { 50 };
        assert!(longest.as_millis() < most_time, "{name}: {longest:?}");
    }
}

#[test]
fn a_view_of_long_texts_is_bounded() {
    let mut b = Build::new();
    let long = b.text(&"w".repeat(30_000));
    let code = vec![
        long,
        long,
        O::Add,
        O::None,
        O::None,
        O::Widget(W::Text),
        O::Jump(0),
    ];
    let program = Rc::new(b.view(code).0);
    let outside = held();
    let limits = Limits {
        memory: MEMORY,
        ..Limits::default()
    };
    let mut vm = Vm::new(program.clone(), &[], limits).unwrap();
    assert_eq!(trapped(go(&mut vm, Entry::View)).fault, Fault::OutOfMemory);
    drop(vm);
    assert_eq!(held(), outside);
}

#[test]
fn states_kept_between_events_are_counted() {
    let mut b = Build::new().states(&["a", "b"]);
    let long = b.text(&"s".repeat(30_000));
    b.event(
        "more",
        0,
        vec![
            O::LoadState(0),
            long,
            long,
            O::Add,
            O::Builtin(Builtin::Append, 2),
            O::StoreState(0),
        ],
    );
    let program = Rc::new(b.init(vec![O::List(0), O::StoreState(0)]).0);
    let outside = held();
    let limits = Limits {
        memory: MEMORY,
        ..Limits::default()
    };
    let mut vm = Vm::new(program.clone(), &[], limits).unwrap();
    assert_eq!(go(&mut vm, Entry::Init), Run::Done);
    let mut kept = 0;
    let fault = loop {
        match go(&mut vm, Entry::Event(0)) {
            Run::Done => kept += 1,
            other => break trapped(other).fault,
        }
    };
    assert_eq!(fault, Fault::OutOfMemory);
    assert_eq!(kept, MEMORY / 60_016);
    let more = Value::list(vec![Value::text(&"t".repeat(60_000))]);
    assert!(!vm.set_state(1, more.clone()));
    // In the place of what is kept there is room.
    assert!(vm.set_state(0, more));
    drop(vm);
    assert_eq!(held(), outside);
}
