# Tap, the language of the phone's own apps

A source file is one app. Blocks are made by indenting, as in Python; `#` starts a comment. It was made small so that a
2B model can write it, and so that every program ends or is stopped.

```
app "Calculator"
uses storage

state shown = ""
state history = []

fn solve(text):
    return str(calc(text))

view:
    text(shown, size="large")
    grid(4):
        buttons("7 8 9 / 4 5 6 * 1 2 3 - 0 . = +", press)
        button("C", clear)
    list(history)

on press(key):
    if key == "=":
        history = append(history, shown + " = " + solve(shown))
        shown = solve(shown)
    else:
        shown = shown + key

on clear():
    shown = ""

test "adds":
    tap("2")
    tap("+")
    tap("3")
    tap("=")
    expect(shown == "5")
```

## Parts, in any order after `app`

| Part | Meaning |
|---|---|
| `app "Name"` | first line, once |
| `uses a, b` | what it asks to be allowed: `time`, `telemetry`, `storage`, `ai`, `network` |
| `state name = expression` | kept between events; the expression may use earlier states |
| `fn name(a, b):` | a function; without `return` it gives `none` |
| `view:` | once; what is shown. It is run again after each event and may not change a state |
| `on name(a):` | an event. A button gives its label, a list the item touched. A handler may leave the parameter out |
| `on tick():` | about ten times a second while the app is in front |
| `on answer(text):`, `on fetched(text):` | the reply to `ask`, `fetch` |
| `test "name":` | the app's own test, with `tap(label)`, `enter(state, value)`, `expect(condition)`. Starts from fresh states |

## Statements

`name = expression`, `name[i] = expression`, `if`/`elif`/`else`, `for item in list:`, `while condition:`, `break`,
`continue`, `return`, `pass`, or a call. A name that is no state is local to its function. A line above the one
that reads it (or a loop around it) must set it; if only one way through sets it, as in one side of an `if`, it is
`none` on the other. `+=`, `-=`, `*=` and `/=` are accepted. In `view:`, `if`, `for` and widgets may be mixed.

## Values

Whole numbers (64 bits; overflow is an error), numbers with a fraction, `true`/`false` (`True`/`False` too), text in `"` or
`'` with `\n \t \" \' \\`, lists `[1, 2]`, maps `{"a": 1}` with text keys in the order they were added, `none` (`None`).
Operators: `or`, `and`, `not`, `== != < <= > >= in`, `+ -`, `* / %`, unary `-`, `a[i]` (negative from the end). `+` joins
texts and lists; text plus a number is an error whose hint says `str(...)`. `/` gives a whole number if it comes out even.
False are `false`, `none`, `0`, `""`, `[]` and `{}`.

Functions: `crates/applang/src/builtins.rs`. Widgets: `crates/applang/src/widgets.rs`.

## Small slips that are accepted

A ``` fence around the program; any indent that is used consistently; `#` comments; `True`, `False`, `None`; `<>`, `&&`,
`||`, `!` (before a comparison or a sum only with brackets around all of it: `!(a == b)`); `def` or `function` for `fn`; `on clear:` without parentheses; `press()` or
`"press"` where a widget names a handler; `label=`, `text=`, `value=` and `handler=`, `on=`, `action=` for a widget's plain
arguments; and a handler written without `on` when a widget names it. Anything else is a fault, not a guess: a fault says
the line, what is wrong and what to write. At most 8 are reported.

## Rules the check adds

The names of built-in functions and widgets cannot name your own functions. A parameter may not have a state's name. `ask`
and `fetch` are for handlers, not for `view:` or `state`. `line`, `rect`, `circle` and `label` draw only on a `canvas`,
which holds nothing else. The names of the app, states,
functions, handlers and tests are at most 256 bytes. Blocks nest at most 16 deep, brackets 32, and one expression 64.

## Not there, on purpose

Imports, classes, exceptions, recursion without a limit, files, addresses, native code, and any function not in the tables.
A source is at most 64 KiB.

## Logarithms and remainders

In code, `log(x)` is the natural logarithm. In a text given to `calc`, as on a calculator, `log` has base 10 and `ln` is
the natural one. The result of `%` has the sign of the divisor, as in Python.
