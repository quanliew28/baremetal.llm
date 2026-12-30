//! Whether an answer holds what was asked for.

use alloc::string::String;

use crate::workload::Question;

/// `needle` in `text`, ignoring ASCII case, and not as part of a longer number
/// or word: "17" is not found in "170".
pub fn holds(text: &str, needle: &str) -> bool {
    let text: String = text.to_ascii_lowercase();
    let needle = needle.to_ascii_lowercase();
    if needle.is_empty() {
        return false;
    }
    let word = |c: Option<char>| c.is_some_and(|c| c.is_ascii_alphanumeric());
    let edge_first = word(needle.chars().next());
    let edge_last = word(needle.chars().next_back());
    text.match_indices(&needle).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = text[at + needle.len()..].chars().next();
        !(edge_first && word(before) || edge_last && word(after))
    })
}

/// An expected answer must come before any forbidden one. A negative question
/// passes when no stored value is given.
pub fn passes(q: &Question, answer: &str) -> bool {
    if q.expected.is_empty() {
        return !q.forbidden.iter().any(|f| holds(answer, f));
    }
    let first = |list: &[String]| {
        list.iter()
            .filter(|n| holds(answer, n))
            .filter_map(|n| answer.to_ascii_lowercase().find(&n.to_ascii_lowercase()))
            .min()
    };
    match (first(&q.expected), first(&q.forbidden)) {
        (Some(e), Some(f)) => e < f,
        (e, _) => e.is_some(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn q(expected: &[&str], forbidden: &[&str]) -> Question {
        let own = |l: &[&str]| l.iter().map(|s| String::from(*s)).collect::<Vec<_>>();
        Question {
            tail: vec![],
            expected: own(expected),
            forbidden: own(forbidden),
            depth: 0,
        }
    }

    #[test]
    fn numbers_and_words_need_their_edges() {
        assert!(holds(" 17.", "17"));
        assert!(!holds("170", "17"));
        assert!(!holds("x17", "17"));
        assert!(holds("LYON!", "Lyon"));
        assert!(holds("密码是4821。", "4821"));
        assert!(!holds("anything", ""));
    }

    #[test]
    fn the_first_of_two_values_counts() {
        assert!(passes(&q(&["7"], &["4"]), "7, not 4"));
        assert!(!passes(&q(&["7"], &["4"]), "4 or 7"));
        assert!(!passes(&q(&["7"], &[]), "nothing"));
        assert!(passes(&q(&[], &["4821"]), "I do not know"));
        assert!(!passes(&q(&[], &["4821"]), "4821"));
    }
}
