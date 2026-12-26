//! What each tool takes and gives.

use agent::policy::Caps;
use agent::schema::{Field, Kind};
use agent::tools::{Effect, ToolSpec};

use crate::builder::MAX_REQUEST;

/// Longest source `apps.update` takes.
pub const MAX_SOURCE: usize = 8 * 1024;

const fn need(name: &'static str, kind: Kind, about: &'static str) -> Field {
    Field {
        name,
        kind,
        required: true,
        about,
    }
}

const fn may(name: &'static str, kind: Kind, about: &'static str) -> Field {
    Field {
        name,
        kind,
        required: false,
        about,
    }
}

const SHORT: Kind = Kind::Text(64);
const TEXT: Kind = Kind::Text(super::MAX_RESULT);
const NUMBER: Kind = Kind::Number;
const BOOL: Kind = Kind::Bool;
const LIST: Kind = Kind::Any;

const APP: Field = need("app", SHORT, "the app's id or name");
const MAYBE_APP: Field = may("app", SHORT, "only this app");
const CUT: Field = need("cut", BOOL, "something was left out");
const OFFSET: Kind = Kind::Int {
    min: 0,
    max: 1 << 40,
};

const fn spec(
    name: &'static str,
    about: &'static str,
    input: &'static [Field],
    output: &'static [Field],
    needs: Caps,
    effect: Effect,
    seconds: u64,
) -> ToolSpec {
    ToolSpec {
        name,
        about,
        input,
        output,
        needs,
        effect,
        budget_ns: seconds * 1_000_000_000,
        repeatable: false,
    }
}

const fn read(
    name: &'static str,
    about: &'static str,
    input: &'static [Field],
    output: &'static [Field],
    needs: Caps,
) -> ToolSpec {
    spec(name, about, input, output, needs, Effect::Reads, 10)
}

const HANDED: &[Field] = &[
    may("app", SHORT, ""),
    need("handed_over", BOOL, ""),
    need("note", TEXT, "not done yet"),
    CUT,
];

const RAN: &[Field] = &[
    need("app", SHORT, ""),
    need("version", NUMBER, ""),
    may("state", SHORT, ""),
    may("previous", NUMBER, ""),
    may("wants", LIST, "permissions it asks and does not have"),
    CUT,
];

/// Every tool of the desk. There are no others.
pub const SPECS: &[ToolSpec] = &[
    read(
        "apps.list",
        "Lists the apps with their ids and versions.",
        &[may("from", Kind::Int { min: 0, max: 1000 }, "skip so many")],
        &[need("apps", LIST, ""), need("count", NUMBER, ""), CUT],
        Caps::READ_APPS,
    ),
    read(
        "apps.inspect",
        "Shows an app's outline, versions, permissions and last failure.",
        &[APP],
        &[
            need("app", SHORT, ""),
            need("name", TEXT, ""),
            need("version", NUMBER, ""),
            may("good", NUMBER, "last proven version"),
            need("open", BOOL, ""),
            need("granted", LIST, ""),
            need("wants", LIST, "asked and not granted"),
            need("versions", LIST, ""),
            may("failure", TEXT, ""),
            need("outline", TEXT, ""),
            CUT,
        ],
        Caps::READ_APPS,
    ),
    read(
        "apps.versions",
        "Lists an app's kept versions, newest first.",
        &[APP],
        &[
            need("app", SHORT, ""),
            need("active", NUMBER, ""),
            need("versions", LIST, ""),
            CUT,
        ],
        Caps::READ_APPS,
    ),
    read(
        "apps.test_results",
        "Tells how the running version did in its tests.",
        &[APP],
        &[
            need("app", SHORT, ""),
            need("version", NUMBER, ""),
            need("from", SHORT, "install or apps.test"),
            need("passed", NUMBER, ""),
            need("failed", NUMBER, ""),
            need("trusted_passed", NUMBER, ""),
            need("trusted_failed", NUMBER, ""),
            may("failure", TEXT, ""),
            CUT,
        ],
        Caps::READ_APPS,
    ),
    read(
        "experiments.history",
        "Lists past attempts to improve apps, newest first.",
        &[MAYBE_APP],
        &[
            need("experiments", LIST, ""),
            need("count", NUMBER, ""),
            CUT,
        ],
        Caps::READ_APPS,
    ),
    read(
        "experience.search",
        "Searches what was tried before and whether it worked.",
        &[need("query", Kind::Text(200), "words"), MAYBE_APP],
        &[need("found", LIST, ""), CUT],
        Caps::READ_MEMORY,
    ),
    read(
        "benchmark.last",
        "Tells the last measured cost of an app, in instructions and bytes.",
        &[MAYBE_APP],
        &[
            need("app", SHORT, ""),
            need("experiment", NUMBER, ""),
            need("version", NUMBER, ""),
            need("before", TEXT, ""),
            may("after", TEXT, "the candidate"),
            CUT,
        ],
        Caps::READ_APPS,
    ),
    read(
        "files.list",
        "Lists the text files and their sizes.",
        &[may("from", OFFSET, "skip so many")],
        &[need("files", LIST, ""), need("count", NUMBER, ""), CUT],
        Caps::READ_MEMORY,
    ),
    read(
        "files.search",
        "Finds lines of the text files that hold some words.",
        &[need("query", SHORT, "text to find")],
        &[need("found", LIST, ""), CUT],
        Caps::READ_MEMORY,
    ),
    read(
        "files.read",
        "Reads a part of a text file.",
        &[
            need(
                "name",
                Kind::Text(super::MAX_NAME_BYTES),
                "as files.list gives it",
            ),
            may("offset", OFFSET, "byte to begin at"),
        ],
        &[
            need("name", TEXT, ""),
            need("text", TEXT, ""),
            need("offset", NUMBER, ""),
            need("size", NUMBER, ""),
            may("next", NUMBER, "offset of the rest"),
            CUT,
        ],
        Caps::READ_MEMORY,
    ),
    spec(
        "apps.create",
        "Asks the app builder for a new app; it is made later.",
        &[need(
            "request",
            Kind::Text(MAX_REQUEST),
            "what the app does",
        )],
        HANDED,
        Caps::DRAFT_APPS,
        Effect::Drafts,
        10,
    ),
    spec(
        "apps.edit",
        "Asks the app builder to change an app; it is done later.",
        &[APP, need("request", Kind::Text(MAX_REQUEST), "the change")],
        HANDED,
        Caps::DRAFT_APPS,
        Effect::Drafts,
        10,
    ),
    spec(
        "apps.evolve",
        "Starts looking for a better version; the user decides on it.",
        &[
            APP,
            need(
                "objective",
                Kind::Choice(&[
                    "latency",
                    "memory",
                    "instructions",
                    "responsiveness",
                    "correctness",
                ]),
                "what to improve",
            ),
        ],
        HANDED,
        Caps::DRAFT_APPS,
        Effect::Drafts,
        10,
    ),
    spec(
        "apps.test",
        "Runs the tests of an app's running version, aside.",
        &[APP],
        &[
            need("app", SHORT, ""),
            need("version", NUMBER, ""),
            need("ok", BOOL, ""),
            need("passed", NUMBER, ""),
            need("failed", NUMBER, ""),
            need("trusted_passed", NUMBER, ""),
            need("trusted_failed", NUMBER, ""),
            may("failure", TEXT, ""),
            CUT,
        ],
        Caps::DRAFT_APPS,
        Effect::Drafts,
        60,
    ),
    spec(
        "apps.open",
        "Opens an app and puts it in front.",
        &[APP],
        RAN,
        Caps::ACTIVATE_APPS,
        Effect::Activates,
        10,
    ),
    spec(
        "apps.close",
        "Closes an open app; what it keeps is saved.",
        &[APP],
        RAN,
        Caps::ACTIVATE_APPS,
        Effect::Activates,
        10,
    ),
    spec(
        "apps.update",
        "Replaces an app with a new source, tested first.",
        &[
            APP,
            need("source", Kind::Text(MAX_SOURCE), "the whole new source"),
            may("note", Kind::Text(200), "what changed"),
        ],
        RAN,
        Caps::ACTIVATE_APPS,
        Effect::Activates,
        60,
    ),
    spec(
        "apps.rollback",
        "Takes an app back to the version before.",
        &[APP],
        RAN,
        Caps::ACTIVATE_APPS,
        Effect::Activates,
        30,
    ),
];
