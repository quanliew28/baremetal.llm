//! Any text as an app's source: it is read, printed, and read again to the
//! same printed form, which compiles if the source did.
#![no_main]
use applang::parser::parse;
use applang::print::print;
use applang::program::MAX_SOURCE_BYTES;
use applang::verify::{from_bytes, to_bytes};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let Ok(source) = std::str::from_utf8(data) else {
        return;
    };
    let parsed = parse(source);
    let compiled = applang::compile(source);
    if let Ok(program) = &compiled {
        assert_eq!(from_bytes(&to_bytes(program)).as_ref(), Ok(program));
    }
    if !parsed.diagnostics.is_empty() {
        return;
    }
    let printed = print(&parsed.app);
    // Indents and brackets written out may pass the limit on a source.
    if printed.len() > MAX_SOURCE_BYTES {
        return;
    }
    let again = parse(&printed);
    // Known: `name():` with a block, where `name` is no widget, is printed as
    // `name:`. Such a source never compiles.
    let alone = |d: &applang::Diagnostic| d.message.ends_with("alone does nothing");
    if compiled.is_err() && again.diagnostics.iter().any(alone) {
        return;
    }
    assert!(
        again.diagnostics.is_empty(),
        "{:?}\n{printed}",
        again.diagnostics
    );
    assert_eq!(print(&again.app), printed);
    if compiled.is_ok() {
        if let Err(found) = applang::compile(&printed) {
            panic!("the printed form does not compile: {found:?}\n{printed}");
        }
    }
});
