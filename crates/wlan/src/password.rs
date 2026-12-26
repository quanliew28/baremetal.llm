//! The password a person typed. Wiped when dropped; `Debug` shows nothing.

use zeroize::Zeroizing;

#[derive(Clone)]
pub struct Password(Zeroizing<alloc::vec::Vec<u8>>);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BadPassword;

impl Password {
    /// 8 to 63 printable ASCII characters, or the key itself as 64 hex digits.
    pub fn new(typed: &[u8]) -> Result<Password, BadPassword> {
        let phrase =
            (8..=63).contains(&typed.len()) && typed.iter().all(|b| (0x20..0x7f).contains(b));
        let key = typed.len() == 64 && typed.iter().all(u8::is_ascii_hexdigit);
        if !phrase && !key {
            return Err(BadPassword);
        }
        Ok(Password(Zeroizing::new(typed.to_vec())))
    }

    /// The 64 digits as the key they spell, if that is what was typed.
    pub(crate) fn raw_key(&self) -> Option<Zeroizing<[u8; 32]>> {
        if self.0.len() != 64 {
            return None;
        }
        let digit = |b: u8| (b as char).to_digit(16).unwrap_or(0) as u8;
        let mut key = Zeroizing::new([0; 32]);
        for (out, pair) in key.iter_mut().zip(self.0.chunks_exact(2)) {
            if let &[high, low] = pair {
                *out = digit(high) << 4 | digit(low);
            }
        }
        Some(key)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }
}

impl core::fmt::Debug for Password {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Password(..)")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;

    #[test]
    fn lengths_and_characters() {
        assert!(Password::new(b"1234567").is_err());
        assert!(Password::new(b"12345678").is_ok());
        assert!(Password::new(&[b'a'; 63]).is_ok());
        assert!(Password::new(&[b'g'; 64]).is_err());
        assert!(Password::new(&[b'a'; 65]).is_err());
        assert!(Password::new(b"1234567\n").is_err());
        let key = Password::new(&[b'a'; 64]).unwrap().raw_key().unwrap();
        assert_eq!(*key, [0xaa; 32]);
        assert_eq!(
            format!("{:?}", Password::new(b"hunter22").unwrap()),
            "Password(..)"
        );
    }
}
