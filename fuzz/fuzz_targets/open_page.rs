//! Any bytes as a stored page: it opens or is refused, without a panic. The
//! first byte asks for the checksum to be made right first, so that the checks
//! behind it are reached.
#![no_main]
use compute::kv::KvCodec;
use context_memory::page::{open_page, seal_page, PageIdentity, PageLayout, PAGE_HEADER_BYTES};
use libfuzzer_sys::fuzz_target;

const LAYOUT: PageLayout = PageLayout {
    slots: 1,
    kv_heads: 1,
    head_dim: 8,
    page_tokens: 16,
    key: KvCodec::Q8 { group: 8 },
    value: KvCodec::Q4 { group: 8 },
};
const ID: PageIdentity = PageIdentity {
    session: 1,
    model: 2,
    sequence: 3,
    rope: 4,
};

/// Bitwise CRC-32, apart from the table in the crate.
fn crc(parts: [&[u8]; 2]) -> u32 {
    let mut c = !0u32;
    for &b in parts.into_iter().flatten() {
        c ^= u32::from(b);
        for _ in 0..8 {
            c = (c >> 1) ^ (0xEDB8_8320 & (c & 1).wrapping_neg());
        }
    }
    !c
}

fuzz_target!(|data: &[u8]| {
    let Some((&mode, rest)) = data.split_first() else {
        return;
    };
    let _ = open_page(&LAYOUT, &ID, 0, 0, rest);
    // A good page with the input xored over it.
    let mut page = vec![0u8; LAYOUT.page_bytes()];
    seal_page(&LAYOUT, &ID, 0, 0, 16, 16, &mut page);
    for (p, &d) in page.iter_mut().zip(rest) {
        *p ^= d;
    }
    if mode & 1 == 1 {
        let at = PAGE_HEADER_BYTES - 4;
        let sum = crc([&page[..at], &page[PAGE_HEADER_BYTES..]]);
        page[at..PAGE_HEADER_BYTES].copy_from_slice(&sum.to_le_bytes());
    }
    if let Ok((info, payload)) = open_page(&LAYOUT, &ID, 0, 0, &page) {
        assert!(info.valid <= LAYOUT.page_tokens);
        assert_eq!(payload.len(), LAYOUT.payload_bytes());
    }
});
