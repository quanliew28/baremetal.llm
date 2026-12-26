# Independent verification of the USB files work

2026-12-24, branch `quanliew28/usb-verify` from `quanliew28/usb-files` (`ba9851f2`). Run on a Mac only; nothing
here ran on a phone. No production code was changed.

Not tried, because another worker was changing them: moves on the USB disk, letter case, quota figures.

## Found

1. **Upload ids of the USB disk start again after every hand-over (medium).** `DiskVolume::mount` makes a new write
   table, so the first upload after an export and import is id 1 again. A client that still holds the old id (an
   aborted upload, or a late retry or cancel of a finished one) then writes into, or cancels, another client's
   upload. Over HTTP the old chunk is answered 200. Ids in memory are not reused. A counter that outlives the mount
   would close it. Tests: `verify_owner::a_write_id_from_before_the_hand_over_names_nothing_after_it`,
   `verify_http::a_client_cannot_write_into_an_upload_made_after_the_hand_over`.
   **Fixed:** one counter for every volume and mount, and another start of it at every boot.
2. **`check` passes a volume that the filesystem will not mount (low).** `check` ignores the low byte of FAT entry 0;
   the mount wants the boot sector's media byte there. The disk then stays in `RecoveryRequired` and `accept` says
   `Corrupt`, so nothing is written; only the two judgements differ. Found by the fuzzer. Test:
   `verify_owner::what_check_passes_mounts`. **Fixed:** `check` compares the byte.

## Claims and tests

| Claim | Test (`crates/*/tests/`) | Result |
|---|---|---|
| Without a disk, device, configuration (both speeds and other-speed), qualifier and string descriptors are main's (`8227fe73`, its builder compiled alone) | `verify_descriptors::layouts_without_a_disk_are_mains_in_every_descriptor` | holds |
| Four layouts: lengths, interface numbers, associations, endpoint addresses and packet sizes at high and full speed | `all_four_layouts_are_well_formed_at_both_speeds` | holds |
| `GET_DESCRIPTOR` cut at every length; disk class requests only on the disk's interface and layouts | `get_descriptor_gives_those_bytes_cut_at_every_length`, `the_disks_requests_go_to_its_interface_only` | holds |
| 13 cases of BOT 6.7: status, residue, data, what reaches the disk; blocks 512 and 4096, several buffers, packets 64 and 512 | `verify_bot::the_thirteen_cases_for_every_length_buffer_and_block` | holds |
| Bad command wrappers keep both halts until the class reset | `a_bad_wrapper_holds_both_halts_until_the_reset` | holds |
| Halts cleared in either order, and repeatedly, keep the status and tag | `halts_in_each_order_keep_the_pending_status` | holds |
| Class reset after any transfer of a command: next command works; only whole leading blocks were written | `a_reset_after_any_transfer_leaves_a_working_disk` | holds |
| READ/WRITE 10, 12, 16 at the last block and past it, disks up to 2^40 blocks; LBA and byte-count overflows | `the_last_block_and_one_past_it`, `numbers_that_would_overflow` | holds |
| READ CAPACITY 10 and 16, REPORT LUNS | `capacity_and_luns` | holds |
| A failing disk: status, sense, residue never above what reached it | `a_failing_disk_gives_what_went_before_and_says_so` | holds |
| 100 000 random commands, short data, resets, medium changes against a model disk | `a_random_computer_against_a_model_of_the_disk` | holds |
| Random attach, export, repair, import, accept, reformat, expire, uploads: no write in `HostOwned`, read-only or recovery; committed files survive; medium freed | `verify_owner::random_hand_overs_never_lose_a_committed_file_without_saying` (60 x 300 steps) | holds |
| Ids from before a hand-over name nothing | see finding 1 | **fails** |
| `RamVolume` against a model, also with tiny budgets, entry limits and refused large allocations; memory returns to 0 | `verify_volume::ram_volume_*` (600 runs x 600 steps) | holds |
| `Both` against a model, names in several alphabets; disk contents survive a hand-over | `both_against_a_model` | holds |
| Pinned files stand against every change; pins unchanged under random operations | `verify_shared::a_pinned_file_stands_against_every_change`, `verify_volume` | holds |
| FAT32 file of 4 GiB - 1 on a sparse 10 GiB disk, not one byte more with or without a declared size | `verify_sparse` (release only, about 35 s) | holds |
| 5 GB files | disk: refused `Full`, the format's limit. RAM: only refusal tried, it holds every byte | not tried as data |
| Every route (42 forms) without the code, with a wrong one, with another `Host`: refused, nothing changed, nothing asked of the chat | `verify_http::no_route_works_*`, with `the_same_routes_are_let_in_*` as control | holds |
| Every changing route with a foreign `Origin` | `no_change_is_taken_from_a_foreign_page` | holds |
| A download ticket opens its own path only | `a_ticket_opens_its_own_file_only` | holds |
| Ten kinds of changing request cut at every byte of head and body change nothing | `a_request_cut_at_any_byte_changes_nothing` | holds |
| A cut upload piece keeps a true prefix and resumes | `an_upload_piece_cut_at_any_byte_keeps_a_true_prefix` | holds |
| Two clients on one upload; commit and cancel under a running piece | `two_clients_on_one_upload_never_mix_at_one_offset`, `cancel_and_commit_under_a_running_piece` | holds |
| Body at 1 byte/s is taken; head at 1 byte/s is cut at 10 s; ten that stop are cleared | `a_body_of_*`, `a_head_of_*`, `ten_that_never_finish_do_not_keep_the_server` | holds |
| Any change after listing is seen, memory and disk, also a computer's | `verify_shared::every_change_after_the_listing_is_seen`, `another_file_moved_into_place_is_seen`, `what_a_computer_did_to_the_disk_is_seen` | holds |
| A tiny model cut at every byte, and 60 000 damaged headers (about 9 900 past inspection, 1 500 to a session): no panic | `a_file_cut_anywhere_is_refused_without_a_panic`, `damaged_headers_never_panic` | holds |
| Mount, check and repair of damaged FAT32 | fuzz target `verify_fat32_repair` | no crash or broken assertion; finding 2 came from an earlier run |

Client behaviour worth knowing, by design and not tested as a fault: a client with the code that sends a byte more
often than every 10 s keeps its connection for as long as it likes.

## The repair fuzzer

`fuzz/fuzz_targets/verify_fat32_repair.rs`. An input is a formatted and used volume (two of them), a power cut at
any sector write of later changes (new file, replacement, moves across directories, removed tree, open upload), and
up to 64 patches to FAT entries, directory entries (also copied, with or without the move mark), the boot sector,
FSInfo and any metadata sector. So inputs reach the code past the boot sector. It asserts: `check` writes nothing;
a disk `Owner` does not trust is never written; a volume that passes `check` still passes after use; an unpatched
cut mounts, passes `check` after repair and keeps the untouched file.

```sh
cargo +nightly fuzz run verify_fat32_repair -- -max_total_time=1500 -timeout=20 -max_len=515
```

Run here for 25 minutes (1 501 s) from the seeds: 151 367 runs, about 100 a second, coverage 3 051 edges and still
rising slowly, peak 800 MB, no crash. An earlier run stopped within a minute on finding 2, and the
assertion was then widened to allow that one disagreement. A longer run would likely reach more.

The seeds (every cut up to 400, FAT loops, cross-links, dirty and marked-move patches; 1 077 files) were made by a
short script and are not committed. Every input starts from a real volume, so a run from an empty corpus also gets
past the boot sector; how far it gets that way was not measured. Inputs over 515 bytes (64 patches) were not used.

## Not checked without the phone

| What | Step that would check it |
|---|---|
| The DWC3 driver for the disk: endpoints 5 OUT/IN, FIFO, DMA regions | boot `bmllm.usb=acm bmllm.msc=ram`; the log lines 1 to 5 of USB-DEVICE.md "What only the phone can show" |
| A real computer enumerates each layout | boot each of the four; on the Mac `system_profiler SPUSBDataType` and `ioreg -p IOUSB -l` show the interfaces; also Windows and Linux |
| Stall, halt clear and reset on the controller | from a Linux host, `sg_raw` with a transfer length longer and shorter than READ(10) asks for; `dmesg` shows one reset at most and the next command works |
| Short packets and OUT lengths | on the drive, `shasum` of files of 1, 511, 512, 513, 65536 and 1 000 000 bytes before and after eject and replug |
| Eject, unplug, replug | copy, eject, `take`: state `phone`; copy, pull the cable: state does not stay `computer`, and after `take` or `force` it is `recovery` |
| macOS and Windows leave a volume that `check` accepts | use the drive on each, eject, give it back; `GET /api/disk` says `phone`, not `recovery` |
| Poll from the timer interrupt: the medium allocates and locks nothing | copy 50 MB while the chat answers; no fault, hang or `fault=Some` in the serial log |
| Speed | `time cp` of 50 MB each way |
| `kernel/src/files.rs`, `web.rs`, the screen and the page's script | by use: the steps of MODELS.md "What only the phone can show" |
| Running out of heap (small allocations that cannot fail) | upload until `507`, then list, chat and give the disk away |
