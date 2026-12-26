# Tap bytecode, version 1

A compiled app is a `Program` (`crates/applang/src/program.rs`). `verify` checks it; `to_bytes` and `from_bytes`
are its byte form. `from_bytes` verifies, and `to_bytes(from_bytes(b)) == b`.

## Bytes

Numbers are little-endian. A *name* is a `u16` length and that many bytes of UTF-8.

| Field | Form |
|---|---|
| magic | `TAPB` |
| version | `u16` |
| total length | `u32`, of the whole file |
| CRC-32 | `u32` (IEEE), of every byte but these four |
| app name | name |
| uses | `u8` count, each a `u8` |
| states | `u16` count, each a name |
| constants | `u16` count; each `0` + `i64`, `1` + `f64` bits, or `2` + `u32` length + UTF-8 |
| functions | `u16` count; each name, `u8` params, `u8` locals, `u16` stack, `u32` n, n instructions, n `u32` source lines |
| init, view | `u16`, `u16` |
| events | `u16` count; each name, `u16` function |
| tests | `u16` count; each name, `u16` function |

Nothing may follow. Every count is checked against its limit and the bytes left before room is made for it.

## Instructions

One byte of opcode, then the operand. `u16`: `0` Const, `24`–`27` Jump, JumpIfFalse, JumpIfFalseKeep,
JumpIfTrueKeep, `28` List, `29` Map, `33` Next, `34` Call. `i32`: `1` Int. `u8`: `5`–`8` LoadLocal, StoreLocal,
LoadState, StoreState, `38` Widget. Two `u8` (which, argument count): `35` Builtin, `36` Host. None: `2` None,
`3` True, `4` False, `9` Pop, `10` Dup, `11`–`23` Add, Sub, Mul, Div, Mod, Neg, Not, Eq, Ne, Lt, Le, Gt, Ge,
`30` Index, `31` SetIndex, `32` Iterate, `37` Return, `39` Close, `40` Tap, `41` Enter, `42` Expect.

There is no `in`: `x in y` is `Builtin(Has, 2)` with `y` pushed first.

## What `verify` requires

- Every constant, local, state, function, jump target and argument count in range, also in code never reached.
- Each instruction is reached with one depth of the stack, iterators in the same places and the same number of
  widgets open. No way runs past the end.
- The stack never exceeds `Function::stack`, which is at most 256.
- An iterator is used only by `Next` (and dropped by `Pop` or `Return`).
- Where a widget or `enter` takes a state or an event, the value is a whole number written in the code
  (`Int` or a whole `Const`), in range. An optional handler may be `None`.
- `Widget` and `Close` balance inside each function; a `Return` leaves no widget open.
- Through calls: the view stores no state; widgets are reached from the view only; `Tap`, `Enter` and `Expect`
  from tests only; `ask` and `fetch` are not reached from init or the view.
- Init, view and test functions have no parameters. State names differ, and event names differ.
- Constant numbers are finite; names are at most 256 bytes; `lines` is as long as `code`; at most 32 widgets are
  open inside one function; the byte form is at most 256 KiB.
- A program whose checking would take more than a fixed amount of work is refused as too tangled.
