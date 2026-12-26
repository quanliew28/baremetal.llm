//! Hugging Face addresses. The `resolve` URL and the `X-Linked-Size` and
//! `X-Linked-Etag` headers are those the `huggingface_hub` library uses; for a
//! file stored with LFS the latter is its SHA-256.

use crate::record::unhex;
use alloc::string::String;
use core::fmt::Write;
use net_http::url::MAX_URL;
use net_http::Error;

fn name(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

fn encode(out: &mut String, text: &str) {
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
}

/// `https://huggingface.co/{repo}/resolve/{revision}/{file}`. No licence is
/// accepted by this: a gated repository answers 401 or 403.
pub fn resolve_url(repo: &str, revision: &str, file: &str) -> Result<String, Error> {
    let dots = |p: &str| p.is_empty() || p == "." || p == "..";
    let long = repo.len() + revision.len() + file.len() > MAX_URL / 3;
    if long
        || repo.split('/').count() > 2
        || !repo.split('/').all(name)
        || dots(revision)
        || file.split('/').any(dots)
    {
        return Err(Error::BadUrl);
    }
    let mut out = String::from("https://huggingface.co/");
    out.push_str(repo);
    out.push_str("/resolve/");
    encode(&mut out, revision);
    for part in file.split('/') {
        out.push('/');
        encode(&mut out, part);
    }
    Ok(out)
}

/// 64 hex digits, as a person types a SHA-256.
pub fn parse_sha256(text: &str) -> Option<[u8; 32]> {
    unhex(text.trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses() {
        assert_eq!(
            resolve_url("org/model-7B", "main", "q/a b#?.gguf").unwrap(),
            "https://huggingface.co/org/model-7B/resolve/main/q/a%20b%23%3F.gguf"
        );
        assert_eq!(
            resolve_url("gpt2", "refs/pr/1", "é").unwrap(),
            "https://huggingface.co/gpt2/resolve/refs%2Fpr%2F1/%C3%A9"
        );
        for (repo, revision, file) in [
            ("", "main", "f"),
            ("a/b/c", "main", "f"),
            ("a/..", "main", "f"),
            ("a b", "main", "f"),
            ("a?x", "main", "f"),
            ("a", "", "f"),
            ("a", "..", "f"),
            ("a", "main", ""),
            ("a", "main", "../f"),
            ("a", "main", "d//f"),
            ("a", "main", "/f"),
        ] {
            assert_eq!(resolve_url(repo, revision, file), Err(Error::BadUrl));
        }
        assert!(resolve_url("a", "main", &"f".repeat(MAX_URL)).is_err());
    }
}
