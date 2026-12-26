//! Pure, host-testable board matching logic for Xiaomi Redmi Note 9 Pro (`joyeuse`).
//!
//! Only explicit `joyeuse` identifiers are accepted as proof of board identity.
//! Generic SoC/family strings (`sm7125`, `atoll`, `miatoll`) and the commercial
//! name (`Redmi Note 9 Pro`, shared with `gram`) are intentionally rejected.

/// Returns `true` only when the FDT `model` or `compatible` string explicitly
/// identifies `joyeuse`.
///
/// `compatible` is parsed as NUL-separated devicetree strings and requires an
/// exact `"xiaomi,joyeuse"` entry (or exact `"joyeuse"`).
pub fn is_joyeuse_board_match(model: &str, compatible: &str) -> bool {
    let compat_match = compatible
        .split('\0')
        .any(|entry| entry == "xiaomi,joyeuse" || entry == "joyeuse");
    let model_match = model
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .any(|token| token.eq_ignore_ascii_case("joyeuse"));
    compat_match || model_match
}

#[cfg(test)]
mod tests {
    use super::is_joyeuse_board_match;

    #[test]
    fn matches_explicit_joyeuse_identifiers() {
        assert!(is_joyeuse_board_match("", "xiaomi,joyeuse\0qcom,sm7125"));
        assert!(is_joyeuse_board_match("", "qcom,atoll\0xiaomi,joyeuse"));
        assert!(is_joyeuse_board_match("Xiaomi joyeuse", ""));
        assert!(is_joyeuse_board_match("Redmi Note 9 Pro (joyeuse)", ""));
    }

    #[test]
    fn rejects_generic_soc_family_and_commercial_names() {
        assert!(!is_joyeuse_board_match("Xiaomi Redmi Note 9 Pro", ""));
        assert!(!is_joyeuse_board_match("", "qcom,sm7125"));
        assert!(!is_joyeuse_board_match("", "qcom,atoll"));
        assert!(!is_joyeuse_board_match("", "xiaomi,miatoll"));
        assert!(!is_joyeuse_board_match(
            "Xiaomi POCO F3",
            "xiaomi,alioth\0qcom,kona"
        ));
        assert!(!is_joyeuse_board_match("", "xiaomi,gram\0qcom,sm7125"));
        assert!(!is_joyeuse_board_match("QEMU Virt", "linux,dummy-virt"));
    }
}
