//! Random operations on a disk against a model.

use super::*;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn path(&mut self) -> String {
        const NAMES: [&str; 8] = [
            "a",
            "two words.txt",
            "Ünïcode",
            "δοκιμή",
            "Привет",
            "模型 三.gguf",
            "🚀🧪",
            "a rather long name that takes several entries of thirty-two bytes each.bin",
        ];
        let depth = 1 + self.below(3);
        let parts: Vec<&str> = (0..depth)
            .map(|_| {
                let at = self.below(NAMES.len());
                NAMES[at]
            })
            .collect();
        parts.join("/")
    }
}

type Model = BTreeMap<String, Option<Vec<u8>>>;

fn within(path: &str, of: &str) -> bool {
    path == of || path.strip_prefix(of).is_some_and(|r| r.starts_with('/'))
}

fn compare(v: &mut DiskVolume, model: &Model) {
    let mut seen = Model::new();
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        for e in v.list(&dir, None, 9999).unwrap() {
            let path = if dir.is_empty() {
                e.name
            } else {
                format!("{dir}/{}", e.name)
            };
            if e.directory {
                dirs.push(path.clone());
                seen.insert(path, None);
            } else {
                let data = get(v, &path);
                seen.insert(path, Some(data));
            }
        }
    }
    assert_eq!(&seen, model);
}

#[test]
fn random_operations_on_a_disk_agree_with_a_model() {
    for seed in 1..=3u64 {
        let mut r = Random(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(seed));
        let disk = Sparse::formatted(34 << 20);
        let mut v = mount(disk.medium(), false);
        let mut model = Model::new();
        let mut open: Vec<(WriteId, String, Vec<u8>)> = Vec::new();
        let (mut commits, mut renames) = (0, 0);
        for step in 0..2400 {
            let path = r.path();
            let parent = crate::ram::split(&path).0;
            let parent_ok = parent.is_empty() || matches!(model.get(parent), Some(None));
            let writing =
                |open: &[(WriteId, String, Vec<u8>)], p: &str| open.iter().any(|w| within(&w.1, p));
            match r.below(10) {
                0 | 1 => {
                    let replace = r.below(2) == 0;
                    if let Ok(id) = v.create(&path, None, replace) {
                        assert!(parent_ok && !matches!(model.get(&path), Some(None)));
                        assert!(replace || !model.contains_key(&path));
                        open.push((id, path, Vec::new()));
                    }
                }
                2 => {
                    if !open.is_empty() {
                        let at = r.below(open.len());
                        let w = &mut open[at];
                        let data = pattern(r.below(3000), step as u8);
                        v.write_at(w.0, w.2.len() as u64, &data).unwrap();
                        w.2.extend(data);
                    }
                }
                3 => {
                    if !open.is_empty() {
                        let (id, path, data) = open.swap_remove(r.below(open.len()));
                        if r.below(5) == 0 {
                            v.abort(id);
                        } else {
                            v.commit(id, None).unwrap();
                            model.insert(path, Some(data));
                            commits += 1;
                        }
                    }
                }
                4 | 5 => {
                    if v.mkdir(&path).is_ok() {
                        assert!(parent_ok && !model.contains_key(&path));
                        model.insert(path, None);
                    }
                }
                6 => {
                    let recursive = r.below(3) == 0;
                    let below = model.keys().any(|k| k != &path && within(k, &path));
                    match v.remove(&path, recursive) {
                        Ok(()) => {
                            assert!(model.contains_key(&path) && (recursive || !below));
                            assert!(!writing(&open, &path));
                            model.retain(|k, _| !within(k, &path));
                        }
                        Err(FileError::Busy) => assert!(writing(&open, &path)),
                        Err(FileError::NotEmpty) => assert!(below && !recursive),
                        Err(e) => assert_eq!(e, FileError::NotFound),
                    }
                }
                _ => {
                    let to = r.path();
                    let replace = r.below(2) == 0;
                    if v.rename(&path, &to, replace).is_ok() && path != to {
                        renames += 1;
                        let to_parent = crate::ram::split(&to).0;
                        assert!(to_parent.is_empty() || matches!(model.get(to_parent), Some(None)));
                        assert!(replace || !model.contains_key(&to));
                        assert!(!within(&to, &path) && !writing(&open, &path));
                        model.remove(&to);
                        let moved: Vec<String> =
                            model.keys().filter(|k| within(k, &path)).cloned().collect();
                        assert!(!moved.is_empty());
                        for old in moved {
                            let value = model.remove(&old).unwrap();
                            model.insert(format!("{to}{}", &old[path.len()..]), value);
                        }
                    }
                }
            }
            if step % 300 == 299 {
                compare(&mut v, &model);
                let (mut medium, flushed) = v.unmount();
                flushed.unwrap();
                open.clear();
                assert_eq!(check(&mut *medium), Ok(()), "seed {seed}, step {step}");
                v = mount(medium, false);
                compare(&mut v, &model);
            }
        }
        assert!(commits > 40 && renames > 20, "{commits} {renames}");
    }
}
