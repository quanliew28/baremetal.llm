//! Properties of the device tree that the shared parser does not keep, found
//! by the full path of their node, with their place in the blob.

use core::ops::Range;

const BEGIN_NODE: u32 = 1;
const END_NODE: u32 = 2;
const PROP: u32 = 3;
const NOP: u32 = 4;

fn be32(dtb: &[u8], at: usize) -> Option<u32> {
    let bytes = dtb.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes(bytes.try_into().ok()?))
}

fn text(dtb: &[u8], at: usize) -> Option<&[u8]> {
    let rest = dtb.get(at..)?;
    rest.get(..rest.iter().position(|&b| b == 0)?)
}

/// Where the value of `name` lies in `dtb`. `path` names the nodes from the
/// root, each with its unit address: `["cpus", "cpu@1"]`.
pub fn find(dtb: &[u8], path: &[&str], name: &str) -> Option<Range<usize>> {
    let strings = be32(dtb, 12)? as usize;
    let mut at = be32(dtb, 8)? as usize;
    // Depth of the open node, and how many of `path` lead to it.
    let (mut depth, mut matched) = (0usize, 0usize);
    loop {
        let token = be32(dtb, at)?;
        at += 4;
        match token {
            BEGIN_NODE => {
                let node = text(dtb, at)?;
                if depth > 0
                    && matched == depth - 1
                    && path.get(matched).is_some_and(|p| p.as_bytes() == node)
                {
                    matched += 1;
                }
                depth += 1;
                at = (at + node.len() + 4) & !3;
            }
            END_NODE => {
                depth = depth.checked_sub(1)?;
                matched = matched.min(depth.saturating_sub(1));
            }
            PROP => {
                let len = be32(dtb, at)? as usize;
                let label = strings.checked_add(be32(dtb, at + 4)? as usize)?;
                let value = at + 8..(at + 8).checked_add(len)?;
                dtb.get(value.clone())?;
                if matched == path.len()
                    && depth == path.len() + 1
                    && text(dtb, label)? == name.as_bytes()
                {
                    return Some(value);
                }
                at = (value.end + 3) & !3;
            }
            NOP => {}
            _ => return None,
        }
    }
}

/// The value of `name` as a number of one or two cells.
pub fn number(dtb: &[u8], path: &[&str], name: &str) -> Option<u64> {
    let value = dtb.get(find(dtb, path, name)?)?;
    match value.len() {
        4 => Some(u64::from(u32::from_be_bytes(value.try_into().ok()?))),
        8 => Some(u64::from_be_bytes(value.try_into().ok()?)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `/ { chosen { a = <7>; }; cpus { cpu@0 { r = [..]; }; cpu@1 { r }; }; r }`
    fn tree() -> Vec<u8> {
        let mut s = Vec::new();
        let word = |s: &mut Vec<u8>, v: u32| s.extend(v.to_be_bytes());
        let node = |s: &mut Vec<u8>, name: &str| {
            s.extend(1u32.to_be_bytes());
            s.extend(name.as_bytes());
            s.push(0);
            s.resize(s.len().next_multiple_of(4), 0);
        };
        let prop = |s: &mut Vec<u8>, label: u32, value: &[u8]| {
            for v in [3, value.len() as u32, label] {
                s.extend(v.to_be_bytes());
            }
            s.extend(value);
            s.resize(s.len().next_multiple_of(4), 0);
        };
        node(&mut s, "");
        prop(&mut s, 2, &1u64.to_be_bytes());
        node(&mut s, "chosen");
        prop(&mut s, 0, &7u32.to_be_bytes());
        word(&mut s, 2);
        node(&mut s, "cpus");
        node(&mut s, "cpu@0");
        prop(&mut s, 2, &2u64.to_be_bytes());
        word(&mut s, 2);
        word(&mut s, 4);
        node(&mut s, "cpu@1");
        prop(&mut s, 0, b"odd");
        prop(&mut s, 2, &3u64.to_be_bytes());
        word(&mut s, 2);
        word(&mut s, 2);
        word(&mut s, 2);
        word(&mut s, 9);
        let mut dtb = Vec::new();
        for v in [0xd00d_feed, 0, 40, 40 + s.len() as u32, 0, 17, 16, 0, 4, 0] {
            word(&mut dtb, v);
        }
        dtb.extend(&s);
        dtb.extend(b"a\0r\0");
        dtb
    }

    #[test]
    fn finds_a_property_only_in_its_own_node() {
        let dtb = tree();
        assert_eq!(number(&dtb, &[], "r"), Some(1));
        assert_eq!(number(&dtb, &["chosen"], "a"), Some(7));
        assert_eq!(number(&dtb, &["chosen"], "r"), None);
        assert_eq!(number(&dtb, &["cpus", "cpu@0"], "r"), Some(2));
        assert_eq!(number(&dtb, &["cpus", "cpu@1"], "r"), Some(3));
        assert_eq!(number(&dtb, &["cpus", "cpu@1"], "a"), None);
        assert_eq!(number(&dtb, &["cpu@1"], "r"), None);
        assert_eq!(&dtb[find(&dtb, &["cpus", "cpu@1"], "a").unwrap()], b"odd");
    }

    #[test]
    fn a_cut_tree_finds_nothing() {
        let dtb = tree();
        for len in 0..dtb.len() {
            let _ = find(&dtb[..len], &["cpus", "cpu@1"], "r");
        }
        assert_eq!(find(&dtb[..60], &["cpus", "cpu@1"], "r"), None);
    }
}
