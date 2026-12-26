# The Tap machine

`crates/applang/src/vm.rs`. One `Vm` holds one app's states. It runs an *entry* (init, view, event or test) a slice
at a time: `start`, then `run(slice)` until it no longer says `Paused`.

## Transactions

An entry that traps or is cancelled leaves the states as they were before it. A test starts from fresh states (init
runs first), and the app's own states and view are untouched by it. A value the user enters while a test is paused
goes to the app's states.

## What the user enters while an entry is paused

`set_state` during a paused init, view or event counts as coming after it. The entry goes on with the values it has, so
it never mixes old and new ones. When it ends, what was entered is put over whatever it stored in those states; when
it traps or is cancelled, the states from before it have it too. `state` gives the entered value at once. A handler
that cleared a field therefore does not clear what was typed while it ran. A value there is no room for is refused
(`false`).

## Fuel

One per instruction, and more for work that grows with what it is given: copying and showing lists and texts,
comparing, searching, sorting, `calc`, and counting memory. Looking up a key of a map reads only the keys of its
length, each as far as it agrees, and costs 1 unit for 128 bytes read; `==` of maps and a map written in the code cost
their keys as often as sorting them reads them. Reading the words of `buttons` for `tap` costs by their length. No instruction does more than 100 000 units; one that
would is `OutOfFuel`. A slice ends once `slice` units are used, so it overruns by one instruction at most.

Measured on an Apple-silicon desktop, release build: about 80 million simple instructions a second; the longest
slice of 20 000 was about 1.5 ms: maps of up to 4096 keys of 4 bytes to 64 KiB, looked into and compared until the
fuel ran out (each slice the fastest of 7 runs, on a busy machine). The slowest was `==` of two maps of 4096 short
keys. A slice in which memory near the 4 MiB
limit has to be counted can take a few milliseconds.

## Memory

Counted against `Limits::memory`: every text, list and map that the states, the states kept for undoing the entry,
the stack or a view hold (a shared one once), the view's nodes and the stack itself. The program's constants are not
the app's and are not counted. Room is asked for before it is allocated.

The machine keeps an upper estimate (the last count plus everything made since). Only when that passes the limit does
it walk what is live and count again; if it still does not fit, the fault is `OutOfMemory`. Because the states of
before an entry are kept, replacing a large value needs room for both. Temporary room outside the count is small: one
text being built, and what counting itself needs. Dropping the `Vm` frees everything.

## Limits of values

Texts and lists stay within `Limits::text` and `Limits::items`; lists and maps are nested at most 32 deep
(`TooDeep`). Values from outside (event argument, `set_state`, host results) are checked the same way. Widgets are
nested at most `Limits::depth`, and never more than 64.

## Values and built-ins

- Whole numbers are checked `i64`; `Overflow` instead of wrapping. `/` gives a whole number if it comes out even.
  `%` takes the sign of the divisor, as in Python. A fraction is never NaN or infinite.
- Whole numbers and fractions compare by worth. `true` is not `1`. Maps are equal whatever the order of their keys.
- `<` and the like work on two numbers or two texts.
- In Rust, `==` on a `Value` or a `Node` is exact (`2` is not `2.0`, the order of keys counts) and has no bound: a few
  lists that hold one another twice make 2^31 ways through. A platform that compares states or views uses
  `Value::eq_within`, the same answer within a budget. `app-host` and `tui` compare values only against constants
  with `==`.
- `str` shows a fraction with at most 12 digits that count (`0.1 + 0.2` is `0.3`, `5.0` is `5`).
- `round` rounds halves away from zero. `log` is the natural logarithm; inside `calc`, `log` is base 10 and `ln`
  natural. Angles are radians; beyond 10^15 they are refused.
- `calc` takes `+ - * / % ^ ( )`, unary minus, decimals, `sqrt sin cos tan log ln exp` with parentheses, `pi`, `π`,
  `× ÷ − √`. Anything else, or no result, gives the text `error`.
- `split` without a separator splits at white space; `join` without one joins with nothing. `slice` takes places
  from the end as below zero and moves places outside to the nearest end.
- `for` goes through the items of a list, the characters of a text or the keys of a map, as they were when it began.
- Mathematical functions are computed from basic `f64` operations (`math.rs`), so results are the same bits
  everywhere.

## Views and tests

A widget's arguments are checked when it is made: sizes and colors are the listed words, numbers are numbers, and
`line`, `rect`, `circle` and `label` are inside a `canvas`, which holds nothing else.

`tap(label)` runs the view and presses the first button with that label, or else the first list item that shows as it,
and only where a dialog is not closed. `enter(state, value)` needs an input, slider or toggle bound to the state:
an input takes text (a number is shown), a slider a number kept inside its bounds and on its step, a toggle on or off.

## The host

A call reaches the `Host` only if the app says `uses` for it and the platform allowed it; else the fault says which.
This holds in tests too: a test that reaches `ask` or `fetch` calls the platform.
