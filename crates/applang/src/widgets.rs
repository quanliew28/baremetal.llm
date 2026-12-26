//! What a view is made of. One table for the checker, the compiler, the
//! machine and the screen.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Widget {
    Text = 0,
    Title = 1,
    Button = 2,
    /// One button for each word of a text or item of a list.
    Buttons = 3,
    /// A line of text the user edits, kept in a state.
    Input = 4,
    /// A number between two bounds, kept in a state.
    Slider = 5,
    /// On or off, kept in a state.
    Toggle = 6,
    List = 7,
    Table = 8,
    /// From 0 to 1.
    Progress = 9,
    Chart = 10,
    Gap = 11,
    Row = 12,
    Column = 13,
    Grid = 14,
    Card = 15,
    Scroll = 16,
    /// Over the rest while its condition holds.
    Dialog = 17,
    /// A drawing 100 wide and as high as said; holds only the shapes below.
    Canvas = 18,
    Line = 19,
    Rect = 20,
    Circle = 21,
    Label = 22,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Param {
    /// Any expression.
    Value,
    /// The name of a state; the machine gets its index.
    State,
    /// The name of an event of the app; the machine gets its index.
    Handler,
    /// May be left out (`none`), given in place or as `name=value`.
    Option(&'static str),
    /// As [`Self::Option`], for a handler.
    OptionalHandler,
}

#[derive(Clone, Copy, Debug)]
pub struct WidgetInfo {
    pub name: &'static str,
    pub widget: Widget,
    /// Every widget has exactly these arguments in a [`crate::vm::Node`];
    /// what the source leaves out is `none`.
    pub params: &'static [Param],
    /// Followed by a colon and a block.
    pub holds: bool,
}

use Param::{Handler, Option as Opt, OptionalHandler, State, Value};
const SIZE: Param = Opt("size");
const COLOR: Param = Opt("color");

macro_rules! widget {
    ($name:literal, $widget:ident, $holds:literal, [$($param:expr),*]) => {
        WidgetInfo { name: $name, widget: Widget::$widget, params: &[$($param),*], holds: $holds }
    };
}

/// `size` is `"small"`, `"normal"`, `"large"` or `"huge"`; `color` is
/// `"accent"`, `"good"`, `"warn"`, `"bad"` or `"dim"`. In the order of
/// [`Widget`]'s numbers.
pub const WIDGETS: &[WidgetInfo] = &[
    widget!("text", Text, false, [Value, SIZE, COLOR]),
    widget!("title", Title, false, [Value]),
    widget!("button", Button, false, [Value, Handler, SIZE, COLOR]),
    widget!("buttons", Buttons, false, [Value, Handler, SIZE, COLOR]),
    widget!("input", Input, false, [State, Opt("hint")]),
    widget!("slider", Slider, false, [State, Value, Value, Opt("step")]),
    widget!("toggle", Toggle, false, [State, Value]),
    widget!("list", List, false, [Value, OptionalHandler]),
    widget!("table", Table, false, [Value]),
    widget!("progress", Progress, false, [Value]),
    widget!("chart", Chart, false, [Value, Opt("kind")]),
    widget!("gap", Gap, false, []),
    widget!("row", Row, true, []),
    widget!("column", Column, true, []),
    widget!("grid", Grid, true, [Value]),
    widget!("card", Card, true, [Opt("title")]),
    widget!("scroll", Scroll, true, []),
    widget!("dialog", Dialog, true, [Value, Opt("title")]),
    widget!("canvas", Canvas, true, [Value]),
    widget!("line", Line, false, [Value, Value, Value, Value, COLOR]),
    widget!("rect", Rect, false, [Value, Value, Value, Value, COLOR]),
    widget!("circle", Circle, false, [Value, Value, Value, COLOR]),
    widget!("label", Label, false, [Value, Value, Value, COLOR]),
];
