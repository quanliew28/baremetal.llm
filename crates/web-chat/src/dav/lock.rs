//! What is kept between requests: the write locks. And the `If` header, which
//! is how a client shows that it holds one.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use file_share::both::{key, DISK};
use file_share::{FileError, Volume};

/// The most locks at one time.
pub const MAX_LOCKS: usize = 64;
/// How long a lock lasts if the client does not say, and at most. A client that
/// goes on refreshes it.
pub const DEFAULT_SECS: u64 = 600;
pub const MAX_SECS: u64 = 3600;

#[derive(Clone, Debug)]
pub struct Lock {
    /// A path of the volume; `""` is the root.
    pub path: String,
    pub token: String,
    pub exclusive: bool,
    /// Depth infinity: all below the path too.
    pub infinite: bool,
    /// The `owner` element as it came, escaped anew.
    pub owner: String,
    pub until_ms: u64,
}

impl Lock {
    pub fn covers(&self, path: &str) -> bool {
        same(&self.path, path) || (self.infinite && below(path, &self.path))
    }
}

/// Whether the two name one file or folder.
pub fn same(a: &str, b: &str) -> bool {
    key(a) == key(b)
}

/// Whether `path` is inside `folder`, not the folder itself.
pub fn below(path: &str, folder: &str) -> bool {
    match folder {
        "" => !path.is_empty(),
        _ => key(path)
            .strip_prefix(&*key(folder))
            .is_some_and(|rest| rest.starts_with('/')),
    }
}

/// A change that locks may forbid.
pub struct Change<'a> {
    pub path: &'a str,
    /// The name appears or goes: a lock on the folder itself forbids that too.
    pub member: bool,
    /// Everything below changes with it.
    pub tree: bool,
}

/// What WebDAV keeps between requests.
#[derive(Debug)]
pub struct State {
    pub locks: Vec<Lock>,
    now_ms: u64,
    key: [u64; 2],
    made: u64,
    /// In every `ETag`: versions begin again with each boot.
    pub salt: u32,
}

impl State {
    pub fn new(seed: u64) -> Self {
        let key = [
            sip([seed, 0x646f_6c6c_6d62], 1),
            sip([seed, 0x7661_642d], 2),
        ];
        Self {
            locks: Vec::new(),
            now_ms: 0,
            key,
            made: 0,
            salt: sip(key, 0) as u32,
        }
    }

    pub fn clock(&mut self, now_ms: u64) {
        self.now_ms = now_ms;
    }

    pub fn now_ms(&self) -> u64 {
        self.now_ms
    }

    /// The volume went away, and its locks with it.
    pub fn forget(&mut self) {
        self.locks.clear();
    }

    /// Drop the locks on the USB disk if it is not on this side now. The
    /// memory is still there then, so the volume as a whole does not say so.
    pub fn disk_away(&mut self, volume: &dyn Volume) {
        let on_disk = |l: &Lock| same(&l.path, DISK) || below(&l.path, DISK);
        // Asked only if a lock is there to lose: this runs at every poll.
        if self.locks.iter().any(on_disk) && volume.stat(DISK).is_ok_and(|e| e.busy) {
            self.locks.retain(|l| !on_disk(l));
        }
    }

    /// Drop the locks of what was renamed: they do not go with it. On the disk
    /// the old name may still find the file, so [`Self::prune`] would not see it.
    pub fn moved(&mut self, from: &str) {
        self.locks
            .retain(|l| !same(&l.path, from) && !below(&l.path, from));
    }

    /// Drop the locks that have run out, and those whose file is gone: the page
    /// or the computer at the USB disk may have removed it.
    pub fn prune(&mut self, volume: &dyn Volume) {
        let now = self.now_ms;
        self.locks
            .retain(|l| now < l.until_ms && volume.stat(&l.path) != Err(FileError::NotFound));
    }

    /// A token that cannot be told from outside: a keyed hash of a count.
    pub fn token(&mut self) -> String {
        self.made += 1;
        let a = sip(self.key, self.made * 2);
        let b = sip(self.key, self.made * 2 + 1);
        format!(
            "opaquelocktoken:{:08x}-{:04x}-4{:03x}-{:04x}-{:012x}",
            a >> 32,
            (a >> 16) & 0xffff,
            a & 0xfff,
            0x8000 | ((b >> 48) & 0x3fff),
            b & 0xffff_ffff_ffff
        )
    }

    /// Whether `change` may be made by one who shows these tokens. If not: the
    /// path of the lock that forbids it.
    pub fn allows(&self, change: &Change<'_>, tokens: &[&str]) -> Result<(), String> {
        let folder = change.path.rsplit_once('/').map_or("", |p| p.0);
        let forbids = |l: &&Lock| {
            l.covers(change.path)
                || (change.member && !change.path.is_empty() && same(&l.path, folder))
                || (change.tree && below(&l.path, change.path))
        };
        for lock in self.locks.iter().filter(forbids) {
            // Of several shared locks on one file, any one is enough.
            let shown = |l: &Lock| same(&l.path, &lock.path) && tokens.contains(&l.token.as_str());
            if !self.locks.iter().any(shown) {
                return Err(lock.path.clone());
            }
        }
        Ok(())
    }

    /// The path of a lock that a new one would clash with.
    pub fn clash(&self, path: &str, exclusive: bool, infinite: bool) -> Option<&str> {
        let meets = |l: &&Lock| l.covers(path) || (infinite && below(&l.path, path));
        let mut found = self.locks.iter().filter(meets);
        found
            .find(|l| exclusive || l.exclusive)
            .map(|l| l.path.as_str())
    }
}

/// SipHash-2-4 of one word.
fn sip(key: [u64; 2], word: u64) -> u64 {
    let mut v = [
        key[0] ^ 0x736f_6d65_7073_6575,
        key[1] ^ 0x646f_7261_6e64_6f6d,
        key[0] ^ 0x6c79_6765_6e65_7261,
        key[1] ^ 0x7465_6462_7974_6573,
    ];
    let round = |v: &mut [u64; 4]| {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    };
    for m in [word, 8 << 56] {
        v[3] ^= m;
        round(&mut v);
        round(&mut v);
        v[0] ^= m;
    }
    v[2] ^= 0xff;
    for _ in 0..4 {
        round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// One condition of a list of the `If` header.
#[derive(Debug, PartialEq, Eq)]
pub enum Term<'a> {
    Token(&'a str),
    Tag(&'a str),
}

/// A list, and the resource it speaks of if the header named one.
#[derive(Debug, PartialEq, Eq)]
pub struct List<'a> {
    pub resource: Option<&'a str>,
    /// Each with whether `Not` stands before it.
    pub terms: Vec<(bool, Term<'a>)>,
}

/// The lists of an `If` header. `None`: it is not as RFC 4918 writes it.
pub fn parse_if(value: &str) -> Option<Vec<List<'_>>> {
    let mut lists = Vec::new();
    let mut resource = None;
    let mut rest = value.trim_start();
    let enclosed = |text: &'_ str, close: char| -> Option<(usize, usize)> {
        let n = text.find(close)?;
        Some((n, n + close.len_utf8()))
    };
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix('<') {
            let (n, used) = enclosed(after, '>')?;
            resource = Some(&after[..n]);
            rest = after[used..].trim_start();
            if !rest.starts_with('(') {
                return None;
            }
            continue;
        }
        let mut inside = rest.strip_prefix('(')?.trim_start();
        let mut terms = Vec::new();
        while !inside.starts_with(')') {
            let not = inside
                .get(..3)
                .is_some_and(|s| s.eq_ignore_ascii_case("not"));
            if not {
                inside = inside[3..].trim_start();
            }
            let close = match inside.chars().next()? {
                '<' => '>',
                '[' => ']',
                _ => return None,
            };
            let (n, used) = enclosed(&inside[1..], close)?;
            let word = &inside[1..=n];
            terms.push((
                not,
                match close {
                    '>' => Term::Token(word),
                    _ => Term::Tag(word),
                },
            ));
            inside = inside[1 + used..].trim_start();
        }
        if terms.is_empty() {
            return None;
        }
        lists.push(List { resource, terms });
        rest = inside[1..].trim_start();
    }
    (!lists.is_empty()).then_some(lists)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_if_header() {
        let got = parse_if("</dav/a> (<t:1> [\"x\"]) (Not <DAV:no-lock>) </dav/b>([W/\"y\"])");
        let list = |resource, terms| List {
            resource: Some(resource),
            terms,
        };
        assert_eq!(
            got.unwrap(),
            [
                list(
                    "/dav/a",
                    alloc::vec![(false, Term::Token("t:1")), (false, Term::Tag("\"x\""))]
                ),
                list("/dav/a", alloc::vec![(true, Term::Token("DAV:no-lock"))]),
                list("/dav/b", alloc::vec![(false, Term::Tag("W/\"y\""))]),
            ]
        );
        for bad in [
            "", "()", "(<a>", "<a>", "(a)", "(<a>) x", "(Not)", "(é)", "(No é)",
        ] {
            assert_eq!(parse_if(bad), None, "{bad}");
        }
    }

    #[test]
    fn what_a_lock_covers_and_forbids() {
        let mut state = State::new(1);
        let token = state.token();
        state.locks.push(Lock {
            path: "d".into(),
            token: token.clone(),
            exclusive: true,
            infinite: false,
            owner: String::new(),
            until_ms: 1,
        });
        let change = |path, member, tree| Change { path, member, tree };
        // Depth 0: the names in the folder, not what the files hold.
        assert!(state.allows(&change("d/a", false, false), &[]).is_ok());
        assert!(state.allows(&change("d/a", true, false), &[]).is_err());
        assert!(state.allows(&change("d/a", true, false), &[&token]).is_ok());
        assert!(state.allows(&change("", false, true), &[]).is_err());
        assert!(state.allows(&change("dd", true, true), &[]).is_ok());
        assert_eq!(state.clash("d/a", true, false), None);
        assert_eq!(state.clash("", true, true), Some("d"));
        state.locks[0].infinite = true;
        assert_eq!(state.clash("d/a", true, false), Some("d"));
        assert!(state.allows(&change("d/a/b", false, false), &[]).is_err());
    }

    #[test]
    fn tokens_differ_and_follow_the_seed() {
        let (mut a, mut b) = (State::new(1), State::new(2));
        let first = a.token();
        assert_ne!(first, a.token());
        assert_ne!(first, b.token());
        assert_ne!(a.salt, b.salt);
        assert_eq!(first.len(), "opaquelocktoken:".len() + 36);
    }
}
