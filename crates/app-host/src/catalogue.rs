//! What the app builder begins with: apps that work and changes that fit
//! them, all written by people.

use crate::builder::{Feature, Template};

const fn feature(id: &'static str, about: &'static str, edits: &'static str) -> Feature {
    Feature { id, about, edits }
}

pub const TEMPLATES: &[Template] = &[
    Template {
        id: "calculator",
        about: "a calculator with keys for numbers and + - * /; also for a scientific one",
        source: include_str!("../catalogue/calculator.tap"),
        features: &[
            feature(
                "square",
                "a Square key that multiplies the displayed number by itself",
                r#"add_handler square():
    shown = str((num(shown) or 0) * (num(shown) or 0))
end
add_widget end button("Square", square)
"#,
            ),
            feature(
                "history",
                "keeps the calculations done and lists them below the keys",
                "add_state history = []
add_line_to solve end history = slice([sum] + history, 0, 20)
add_widget end list(history)
add_handler forget():
    history = []
end
add_widget end button(\"Clear history\", forget, color=\"dim\")
",
            ),
            feature(
                "scientific",
                "keys for square root, sine, cosine, tangent, logarithm, power and pi",
                "add_widget end buttons(\"sqrt( ^ pi log( sin( cos( tan( ln(\", press)
",
            ),
            feature(
                "memory",
                "keys to store a number and use it again (M+, MR, MC)",
                "add_state memory = 0
add_handler remember():
    memory = memory + (num(shown) or 0)
end
add_handler recall():
    shown = shown + str(memory)
end
add_handler clear_memory():
    memory = 0
end
add_widget end text(\"memory \" + str(memory), size=\"small\", color=\"dim\")
add_widget end button(\"M+\", remember)
add_widget end button(\"MR\", recall)
add_widget end button(\"MC\", clear_memory)
",
            ),
        ],
    },
    Template {
        id: "stopwatch",
        about: "measures how long something takes, with laps",
        source: include_str!("../apps/stopwatch.tap"),
        features: &[],
    },
    Template {
        id: "countdown",
        about: "a timer that counts down from a chosen time and says when it is over",
        source: include_str!("../catalogue/countdown.tap"),
        features: &[feature(
            "minutes",
            "buttons for 1, 5, 10 and 25 minutes",
            "add_handler minutes(label):
    seconds = num(label) * 60
end
add_widget end text(\"minutes\", size=\"small\", color=\"dim\")
add_widget end buttons(\"1 5 10 25\", minutes)
",
        )],
    },
    Template {
        id: "converter",
        about: "converts units of length, weight, volume and temperature",
        source: include_str!("../apps/converter.tap"),
        features: &[],
    },
    Template {
        id: "notes",
        about: "writes down short notes and keeps them",
        source: include_str!("../apps/notes.tap"),
        features: &[],
    },
    Template {
        id: "todo",
        about: "a list of things to do or to buy, to tick off",
        source: include_str!("../catalogue/todo.tap"),
        features: &[feature(
            "progress",
            "a bar that shows how much of the list is done",
            "add_widget end progress(1 - open() / max(len(tasks), 1))
",
        )],
    },
    Template {
        id: "tip",
        about: "splits a bill between people, with a tip in percent",
        source: include_str!("../catalogue/tip.tap"),
        features: &[],
    },
    Template {
        id: "counter",
        about: "counts up and down with two buttons",
        source: include_str!("../catalogue/counter.tap"),
        features: &[
            feature(
                "reset",
                "a button that sets the count back to 0",
                "add_handler reset():
    count = 0
end
add_widget end button(\"Reset\", reset, color=\"warn\")
",
            ),
            feature(
                "steps",
                "buttons to count in steps of 1, 5 or 10",
                "add_handler choose_step(label):
    step = num(label)
end
add_widget end text(\"step \" + str(step), size=\"small\", color=\"dim\")
add_widget end buttons(\"1 5 10\", choose_step)
",
            ),
            feature(
                "goal",
                "a goal that is set with a slider, and a bar towards it",
                "add_state goal = 10
add_widget end slider(goal, 1, 100)
add_widget end progress(min(max(count / goal, 0), 1))
",
            ),
        ],
    },
    Template {
        id: "dice",
        about: "rolls a die and lists the last rolls",
        source: include_str!("../catalogue/dice.tap"),
        features: &[
            feature(
                "clear",
                "a Clear button to empty the history of rolls",
                r#"add_handler clear_rolls():
    rolls = []
end
add_widget end button("Clear", clear_rolls)
"#,
            ),
            feature(
                "sides",
                "chooses how many sides the die has",
                "add_widget end slider(sides, 2, 20)
",
            ),
        ],
    },
    Template {
        id: "monitor",
        about: "shows the device's temperature, battery and memory",
        source: include_str!("../apps/monitor.tap"),
        features: &[],
    },
];
