# Phases 61–76: module contracts

The coordinator owns these signatures. A worker who needs another one asks first. Each module lives in `crates/context-memory/src`, is `no_std + alloc`, contains no `unsafe`, allocates only in constructors and in calls documented as such, and does checked arithmetic on every size that comes from a configuration or from storage. All allocation uses `crate::try_vec`. Errors are `ContextError` values. Panics on input from storage are bugs.

Words used the same way everywhere:

- **slot**: index of an attention layer among the layers with a KV cache (`0..attn_layers`).
- **row**: one KV head's `head_dim` values for one token. Keys are stored *after* RoPE at their logical position.
- **chunk**: consecutive tokens of one forward pass, at most 128.
- **page**: `page_tokens` consecutive tokens of one slot. **extent**: the pages of all slots for the same tokens. Page `n` covers tokens `sinks + n * page_tokens ..`.

## page.rs

```rust
pub struct PageLayout { pub slots: u16, pub kv_heads: u16, pub head_dim: u16, pub page_tokens: u16,
                        pub key: KvCodec, pub value: KvCodec }
impl PageLayout {
    pub fn payload_bytes(&self) -> usize;        // one slot: for each kv head all key rows, then all value rows
    pub fn page_bytes(&self) -> usize;           // PAGE_HEADER_BYTES + payload
    pub fn extent_bytes(&self) -> usize;         // slots * page_bytes
    pub fn key_range(&self, kv_head: usize) -> Range<usize>;    // inside a payload
    pub fn value_range(&self, kv_head: usize) -> Range<usize>;
}
pub struct PageIdentity { pub session: u64, pub model: u64, pub sequence: u32, pub rope: u32 }   // digests
pub fn seal_page(layout:&PageLayout, id:&PageIdentity, slot:u16, page:u64, first_token:u64, valid:u16, buf:&mut [u8]);
pub fn open_page<'a>(layout:&PageLayout, id:&PageIdentity, slot:u16, page:u64, buf:&'a [u8]) -> Result<(PageInfo,&'a [u8]), ContextError>;

pub trait PageStore: core::fmt::Debug + Send {
    fn kind(&self) -> StorageKind;               // Ram | File | Native. Ram is never reported as storage
    fn put_extent(&mut self, page: u64, bytes: &[u8]) -> Result<(), ContextError>;
    fn read(&mut self, page: u64, offset: usize, buf: &mut [u8]) -> Result<(), ContextError>;
    fn remove(&mut self, page: u64) -> Result<(), ContextError>;
    fn flush(&mut self) -> Result<(), ContextError>;
    fn clear(&mut self) -> Result<(), ContextError>;     // forgets the session's pages, nothing else
    fn stats(&self) -> StoreStats;               // bytes held, read, written, reads, writes, dropped extents
}
pub struct RamPageStore;                          // quota in bytes
pub struct FilePageStore<S: FileStore>;           // one file per extent below its own directory; quota; write budget
pub struct FramePool;                             // fixed frames of page_bytes, (slot,page) -> frame, LRU, pin/unpin
```

The header holds magic, format version, session, model, sequence and RoPE digests, slot, page, first token, valid count, codecs, head layout, payload size and a CRC-32 over header and payload. On a full store `put_extent` fails with `StorageError::QuotaExceeded`; the manager then removes the oldest extent and counts its tokens as dropped.

## index.rs

```rust
pub struct PageIndex;   // fixed capacity in entries per slot; bytes() is exact and never grows
impl PageIndex {
    pub fn plan_bytes(slots,kv_heads,head_dim,entries) -> Result<u64,ContextError>;
    pub fn new(slots: usize, kv_heads: usize, head_dim: usize, entries: usize) -> Result<Self, ContextError>;
    /// keys: per kv head `rows * head_dim` f32 values
    pub fn insert(&mut self, slot: usize, page: u64, rows: usize, keys: &[f32]) -> Result<(), ContextError>;
    pub fn remove_before(&mut self, page: u64);
    /// queries: `n` rows of `heads * head_dim`, turned at their logical position. Fills `out` with at most
    /// `out.len()` distinct pages in ascending order, all `< before`; returns how many.
    pub fn select(&mut self, slot: usize, queries: &[f32], heads: usize, policy: RetrievalPolicy,
                  before: u64, out: &mut [u64]) -> usize;
}
```

An entry holds, per KV head, an `i8` smallest and largest value per dimension with an outward-rounded `f16` scale (HorizonKV's box). When the index is full, the two oldest neighbours of the smallest equal span become one entry covering both; `select` then returns pages of that run, newest first, within `out`.

## prefetch.rs

`Prefetcher`: a fixed ring of page buffers owned by the prefetcher, requests carry a generation, `cancel_all` makes every earlier request stale, a stale or late buffer is never returned. Works without threads: `poll(&mut self, store: &mut dyn PageStore, reads: usize)` does bounded work on the caller's thread.

## orbital.rs

`OrbitalMemory`: bounded text records with source, position, day, supersedes-links; `observe`, `recall`, `forget`, `clear`, `export`/`import` bytes.

## caps.rs, estimate.rs, policy.rs, switch.rs

`caps::validate(&ContextConfig, &ModelGeometry, &HostFacts) -> Result<(), Refusal>` where `Refusal { axis, reason, remedy }`. `estimate::estimate(&ContextConfig, &ModelGeometry, session_native: KvCodec) -> Result<MemoryEstimate, ContextError>`. `policy::choose` (Auto, deterministic, hysteresis, reason text) and named, versioned, model-aware profiles. `switch::plan(from, to, facts) -> Transition { class, lossy, note, peak_bytes }`.
