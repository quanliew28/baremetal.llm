# An app's view on the screen

`tui::apps::AppView` (feature `apps` of `crates/tui`) draws the tree that `Vm::view()` returns and turns touches and
keys into actions. It knows neither the machine nor storage.

```
view = AppView::new(framebuffer_info, area, theme, font_choice, dpi)
view.show(title, vm.view(), &|i| state i)     after every run of the view
view.input(event)     view.tick(now_ns)
for action in view.take_actions()             act, run the view, show again
while view.needs_paint() { view.paint(fb) }
```

| Action | When |
|---|---|
| `Event { handler, argument }` | a button (its label), or an item of a list (the item) |
| `Set { state, value }` | a field was edited, a slider moved, a toggle pressed; only the last of a run is kept |
| `Close`, `Menu` | the marks in the title bar |

Apply `Set` actions before the next `show`, which takes what the states then hold.

## Screen

A title bar, then the page. Every control is at least `min_touch_target_px` high and wide, except on a screen too
low for that. A press shows at once and counts when the finger lifts on the same control; sliding off it does nothing.

- A page higher than the screen is dragged and glides. `scroll` is a part of at most two thirds of the page's height
  that scrolls by itself; at its end the page goes on.
- A row shares its width by need; buttons alone get equal widths. Children that would be narrower than a touch target
  go to a further line. A grid has equal cells and fewer columns than asked when they would be too narrow. Three or
  more rows of buttons grow, or shrink, towards the height of the screen.
- A large or huge text takes a smaller size before it wraps.
- `dialog` lies over the page, which is darkened and takes no touches. The title bar still does, so a dialog without a
  button cannot trap the user.
- A touch on a field opens the on-screen keyboard and keeps the field visible. Enter, Tab, Escape or HIDE end it.
  Hardware keys type too; the volume keys scroll; Escape otherwise closes the app.
- A widget with an argument of the wrong kind is a marked box that says what is wrong.

## Limits

| What | Most | Beyond it |
|---|---|---|
| widgets | 512 | left out, and the page says so |
| characters of a text | 4096 | cut, ending `[cut]` |
| characters of all texts | 65536 | cut, ending `[cut]` |
| items of one list, table or `buttons` | 256 (1024 in all) | left out, and the page says so |
| columns of a table | 8 | left out, and the page says so |
| widgets inside one another | 16 | a marked box |
| wrapped lines of all texts | 2048 | ending `…` |

A slider computes in millionths; whole bounds beyond about 9·10^12 are held at that.

## Drawing

The screen is a list of shapes. After a change the old and new list are compared and only the rectangles that differ are
drawn again, about 700,000 pixels a call, so drawing a part gives the same pixels as drawing all. Call `invalidate` when
something else has drawn over the area.

Pictures of five example apps: `cargo run -p tui --features apps --example app_screens`, then
`tools/ppm2png.py target/app-screens/*.ppm`.

Measured on the development computer (Apple silicon, release build, 1080x2400, the monitor example, average of 100):
a full paint 0.9 to 1.0 ms, a change of one label 0.033 ms. Not measured on the phone.

## Launcher

`tui::apps::desk::Desk` (feature `apps`) is a [`Guest`](../../crates/tui/src/guest.rs) with the command `/apps`. It owns
the `app_host::manager::Manager` over a `FileStore` and one `AppView`; its own screens are lists of the same widgets apps
use. `/apps` shows the launcher; `/apps <name>` opens the app named by its name or id, or by enough of it to fit only one.

| Screen | What is on it |
|---|---|
| Apps | a card for each app: its name (touch: open), version, state, `More`. Damaged apps say why and can be removed |
| More | `Open`, `Versions`, `Take back` (when there is one before), `Source`, `Remove` (asks) |
| Versions | newest first: who made it, the note, tests passed; `Go back to N` or `Use version N` asks, then tries it again |
| Source | read only, scrolls |
| the app | its view. The menu mark goes back to Apps with the app kept open; the close mark closes it |
| This app stopped | what happened, `Restart`, `Take back`, `Close` |

States in words: new, on trial, ready, running in the background, taken back and why, not started and why, damaged.
A notice takes the title's place for four seconds. In the other screens the title bar's marks go back to Apps.

**Built-in apps** (`app_host::builtin`): Calculator, Notes, Stopwatch, Converter, Monitor, each with trusted tests. They
are installed once, as version 1 of origin template, on a store that never had them (`desk/seeded` marks that); a removed
one stays removed until the empty launcher's `Add the built-in apps`. A later source of the same name must pass the
trusted tests.

**Device.** `Sensors` gives `now`, temperature, battery and memory; by default what `GuestContext` tells. The battery
is known on the phone with `bmllm.battery=on`. A reading that is not known reaches the app as the text `unknown`. `ask` and `fetch` go to one function
(`set_outside`), which refuses until replaced. Apps installed with `Desk::install` may use `time`, `telemetry` and
`storage`.

**Turns.** One turn handles the input, gives the app in front 20 000 instructions (`TURN_SLICE`), rebuilds the view if
it changed and paints about 700 000 pixels. It asks for turns without a pause only while something is running, drawing
or gliding. `close` saves states, closes every app and drops the picture; the manifests stay.

**Measured** on the development computer (Apple silicon, release build) with the `desk_screens` example, the longest turn
at 320x240, 1024x768 and 1080x2400: built-in apps 0.2 to 0.75 ms; handlers that loop for ever over sums, sorts or texts
0.1 to 0.9 ms, with single outliers of 2.6 and 3.7 ms in the text loop. The computer was busy with other work. Not
measured on the phone.

Pictures: `cargo run --release -p tui --features apps --example desk_screens`, then
`tools/ppm2png.py target/desk-screens/*.ppm`.
