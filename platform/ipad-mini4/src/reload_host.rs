//! Stands in for `reload.rs` where the tests run: no kernel is started there.

pub const ARGS: usize = 512;

pub fn set_dtb(_address: usize, _len: usize) {}

pub fn property(_path: &[&str], _name: &str, _out: &mut [u8]) -> Option<usize> {
    None
}

pub fn set_args(_args: &str) -> bool {
    false
}

pub fn start(_file: &crate::storage::Room) {}

pub fn park_if_asked() {}
