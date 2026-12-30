# Saved sessions (Phase 69)

A session on managed context memory can be written to a `FileStore` and restored into a new session, which then continues with the same tokens and bit-identical logits. The code is `context_memory::session` (container, vault, page hold) and `inference_core::managed_session` (what only the session knows). Full-cache sessions cannot be saved.

## Privacy: nothing is encrypted

Saving is off. A vault cannot be opened without a `Consent`, which the front end makes from the user's own choice (`Consent::from_user_choice`).

What is saved is in clear text:

- the keys and values of the exact window and the pages;
- the recurrent state and the last logits;
- factual records (`OrbitalMemory::export`), which are the text itself;
- the token history, if the caller passes it, and the caller's sampler bytes;
- with pages in files, the page files.

The conversation can be recovered from these. Records and token history give it directly; keys and values carry enough of the tokens to reconstruct them. Anyone who can read the storage can read the conversation. Deleting removes the files through the `FileStore`; it does not promise that the medium no longer holds their bytes.

No cipher was written here. A home-made cipher without a reviewed design, a key kept somewhere the reader of the storage cannot reach, and a way to get that key from the user would look like protection and not be it. Encryption belongs below the `FileStore` or in a reviewed library with real key handling. Neither exists on the bare-metal target today. The CRCs detect damage, not tampering.

## Container

Little-endian. `BMSESS\0\0`, format version (u32), then sections `tag(4) length(u64) payload crc32`, then `END.` and a CRC-32 over the magic, version, and every section's tag, length and CRC.

| section | contents |
| --- | --- |
| `HEAD` | session id, model digest, tokenizer digest, architecture, every configuration axis and parameter except the write budget, RoPE digest, window number types, logical position |
| `RECU` | recurrent state, convolution state, logits |
| `XTRA` | sampler bytes, orbital bytes, token history (optional) |
| `WIND` | shape of the window, counters, sink rows, ring rows |
| `TIER` | page table (first, next, holes), page identity and layout, current page choices, counters |
| `PAGE` | RAM store: the extents. File store: one CRC per page over its page headers |

The page index is not saved. It is rebuilt from the pages. The model and tokenizer digests are computed by the caller.

The container is streamed through a callback in pieces. No copy of the whole state is made.

## Restore

Checksums, identity, configuration, sizes, the page table and every page (opened with `open_page`) are checked before anything changes. Every failure is a named `ContextError`, and the session is left empty. `load_session` with nothing saved returns `NotFound` and leaves the session as it is.

LFM3's `hidden()` of the last step is not saved. A session with a picture or sound that has not been read yet cannot be saved.

## Read-ahead

With `prefetch > 0`, which pages a layer attends to depends on reads still in flight. Saving therefore makes the newest choice take effect at once and empties the page frames and the read-ahead ring, in the running session too. A session that was saved can differ from one that was not, for less than one refresh interval. Without read-ahead saving changes nothing.

## The vault

```
<root>/s<session>/a.commit, a-00000.part, a-00001.part, ...
<root>/s<session>/b.commit, b-00000.part, ...
<root>/s<session>/pages/        page files, if the host puts them here
```

`FileStore` promises only that `write_atomic` replaces one whole file. A save therefore:

1. picks the slot that does not hold the newest whole generation;
2. removes that slot's commit record;
3. writes the parts (1 MiB, or smaller by `with_part_bytes`), skipping each one whose file already has the same length and CRC;
4. removes parts left from a longer save;
5. writes the commit record: generation number, length, part CRCs, page range.

A generation counts only if its commit record and every part check out. The newest such one is restored, else the previous one. A save cut at any storage call leaves the previous generation.

The quota counts the commit records and parts of all sessions below the root. Both generations of a session count, so plan for twice the container. `delete` removes that session's commit records, parts and page files, and no other file. `list` shows sessions with a whole generation.

## Pages in files

Pages in memory are copied into the container. Pages in files are not; the container refers to them. A checkpoint must not refer to pages that were deleted or written again, so:

- the host wraps the file store in `KeptPageStore` and keeps a clone of its `PageHold`;
- `save_session` and `load_session` require that hold and set it to the page ranges of both generations' commit records;
- removing a held page is deferred until no commit record names it (deferred deletion until a later commit);
- a held page is not overwritten with other contents. The write fails, the session counts a hole, and the number reads as missing until the store is cleared.

Kept pages count against the page store's quota. Size it for the live pages plus those of two generations. When it is full, eviction of a held page frees nothing, and new pages become holes (`page_errors` and `dropped_tokens` show it).

Give each conversation its own session id and page directory. A new conversation in the directory of a saved one cannot write the page numbers the checkpoint holds.

Deferred deletions are kept in memory. After a restart, pages that were waiting to be deleted can stay as files and count against the quota until the session's page directory is cleared or the session deleted.

`save_to` and `restore_from` work on a plain stream. With pages in files the caller then has to set the hold itself, before the first restore, or a failed restore clears the pages.

## Limits

- The index rebuilt from the pages is the same as the saved one only while the index never merged entries after pages were evicted, and there are no holes. Otherwise the restored session may choose other pages than the running one would.
- The container has at most 16 sections and one of each.
- Versions are not converted: another format version is refused.
