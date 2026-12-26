#[cfg(test)]
use alloc::boxed::Box;
#[cfg(test)]
use alloc::vec::Vec;

#[cfg(test)]
pub fn bytes(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[cfg(test)]
pub fn hex<const N: usize>(text: &str) -> Box<[u8; N]> {
    Box::new(bytes(text).try_into().unwrap())
}

/// A generator that is the same on every run.
pub fn random(mut seed: u64) -> impl FnMut(&mut [u8]) -> bool {
    move |out| {
        for byte in out {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *byte = (seed >> 24) as u8;
        }
        true
    }
}
