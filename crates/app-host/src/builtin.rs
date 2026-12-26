//! The apps that come with the image, each with tests it cannot see.

use alloc::string::String;
use alloc::vec::Vec;

use crate::trial::TrustedTest;

/// Name, source, and trusted tests in the text [`trusted`] reads.
pub const APPS: &[(&str, &str, &str)] = &[
    (
        "Calculator",
        include_str!("../apps/calculator.tap"),
        CALCULATOR,
    ),
    ("Notes", include_str!("../apps/notes.tap"), NOTES),
    (
        "Stopwatch",
        include_str!("../apps/stopwatch.tap"),
        STOPWATCH,
    ),
    (
        "Converter",
        include_str!("../apps/converter.tap"),
        CONVERTER,
    ),
    ("Monitor", include_str!("../apps/monitor.tap"), MONITOR),
];

/// Splits `text` into tests: each begins with a line `test <name>` and holds
/// the steps of [`TrustedTest::parse`].
pub fn trusted(text: &str) -> Result<Vec<TrustedTest>, String> {
    let mut tests = Vec::new();
    let mut name: Option<&str> = None;
    let mut steps = String::new();
    for line in text.lines().chain(["test "]) {
        match line.strip_prefix("test ") {
            Some(next) => {
                if let Some(name) = name {
                    tests.push(TrustedTest::parse(name, &steps)?);
                }
                name = Some(next);
                steps.clear();
            }
            None => {
                steps.push_str(line);
                steps.push('\n');
            }
        }
    }
    Ok(tests)
}

const CALCULATOR: &str = r#"
test precedence
tap 2
tap +
tap 3
tap *
tap 4
tap =
expect state shown "14"
test decimals
tap 0
tap .
tap 1
tap +
tap 0
tap .
tap 2
tap =
expect state shown "0.3"
test division by zero is a message
tap 7
tap /
tap 0
tap =
expect text Cannot divide by zero
expect state shown "7/0"
expect no-trap
test clear and delete
tap 1
tap 2
tap Del
expect state shown "1"
tap C
expect state shown ""
test history
tap 6
tap *
tap 7
tap =
expect text 6*7 = 42
tap 5
expect state shown "5"
tap 6*7 = 42
expect state shown "42"
tap Clear history
expect state history []
"#;

const NOTES: &str = r#"
test adds
enter draft "buy milk"
tap Add
expect state notes ["buy milk"]
expect state draft ""
test empty is not added
tap Add
expect state notes []
test newest first
enter draft "one"
tap Add
enter draft "two"
tap Add
expect state notes ["two", "one"]
test changes a note
enter draft "one"
tap Add
tap one
enter draft "uno"
tap Save
expect state notes ["uno"]
test deletes and cancels
enter draft "a"
tap Add
tap a
tap Cancel
expect state notes ["a"]
tap a
tap Delete
expect state notes []
"#;

const STOPWATCH: &str = r#"
test counts
tap Start
clock 75
tap Stop
expect text 01:15.0
test stopped time stands still
tap Start
clock 10
tap Stop
clock 100
tick 1
expect text 00:10.0
test laps
tap Start
clock 5
tap Lap
clock 8
tap Lap
expect text 2.  00:08.0   +00:03.0
test resumes
tap Start
clock 4
tap Stop
clock 20
tap Start
clock 26
tap Stop
expect text 00:10.0
test reset
tap Start
clock 9
tap Lap
tap Reset
expect text 00:00.0
expect state laps []
"#;

const CONVERTER: &str = r#"
test length
expect text 0.6214
expect text 1000
test weight
tap Weight
enter amount "2"
expect text 4.4092
test temperature
tap Temp
enter amount "100"
expect text 212
expect text 373.15
test other unit
tap Temp
tap F
enter amount "32"
expect text 273.15
test not a number
enter amount "abc"
expect text Type a number
expect no-trap
"#;

const MONITOR: &str = r#"
test measures
tap Measure now
expect text 40 C
expect text 80 %
expect text 1024 MB
expect text 8192 MB
test ticks
tick 25
expect no-trap
expect state temp 40
test keeps measuring
tick 100
expect state charge 80
test button is there
expect button Measure now
test running time
clock 180
tick 1
expect text 3 min
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trial::trial;
    use applang::program::Use;
    use applang::vm::Limits;

    #[test]
    fn every_app_passes_its_own_and_trusted_tests() {
        for (name, source, text) in APPS {
            let program = alloc::rc::Rc::new(applang::compile(source).expect(name));
            assert_eq!(program.name, *name);
            let tests = trusted(text).expect(name);
            assert!(tests.len() >= 5, "{name}");
            let uses = [Use::Storage, Use::Time, Use::Telemetry];
            let found = trial(&program, &uses, Limits::default(), &tests);
            assert!(found.passed(), "{name}: {:?}", found.first_failure);
        }
    }
}
