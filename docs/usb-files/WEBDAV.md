# WebDAV (`/dav/`)

The files of the phone for Finder, Windows, davfs2 and `curl`, over the USB
cable's network: RFC 4918, classes 1 and 2. The code is
`crates/web-chat/src/dav/`. Tried on a Mac against a test server; **not run on a
phone**.

## Connecting

The address is `http://192.168.77.1/dav/`. Any user name; the password is the
six-digit code on the phone's screen. `curl` may send `X-Code` instead.

**HTTP and Basic are not encrypted.** Anyone who can read the cable's traffic
sees the code and the files.

- **macOS:** Finder, Cmd-K, the address, then any name and the code. Or in a
  terminal: `mkdir ~/phone && mount_webdav -i http://192.168.77.1/dav/ ~/phone`,
  and `umount ~/phone` afterwards.
- **Windows (untested):** "Map network drive" with the address. By Microsoft's
  settings, its client sends Basic over plain HTTP only if `BasicAuthLevel` is 2
  under `HKLM\SYSTEM\CurrentControlSet\Services\WebClient\Parameters`, and
  refuses files over `FileSizeLimitInBytes` there (about 50 MB); restart the
  `WebClient` service after a change.
- **Linux (untested):** `sudo mount -t davfs http://192.168.77.1/dav/ /mnt`, or
  the file manager with `dav://192.168.77.1/dav/`.
- **curl:** `curl -u x:CODE -T file http://192.168.77.1/dav/file`.

## Methods

| Method | What it does | Limits |
|---|---|---|
| `OPTIONS` | `DAV: 1, 2` and `Allow` | needs the code too |
| `GET`, `HEAD` | a file, with one `Range`, `If-Range`, `ETag`; a folder as `name size` lines | several ranges give the whole file |
| `PUT` | new or replaced file, any length, chunked or not, `Expect: 100-continue` | the old file stays until all has come; fewer or more bytes than `X-Expected-Entity-Length` are refused (400); `Content-Range` is refused (400) |
| `DELETE` | a file or a folder with all in it | not the top folder, nor `USB disk` itself (403) |
| `MKCOL` | one folder | no body (415) |
| `COPY` | file or folder, `Depth` 0 or infinity, `Overwrite` | 1 MiB or 32 entries in one poll; the target is as before if it fails |
| `MOVE` | rename; across the memory and the USB disk, a copy and then a removal | see below |
| `PROPFIND` | `allprop`, `propname`, `prop`; `Depth` 0, 1 or infinity (the default) | infinity is done, down to the 16 parts a path may have; long listings come in chunks |
| `PROPPATCH` | answers each property | **keeps nothing**: setting gives 403, removing what is not kept 200 |
| `LOCK` | exclusive or shared write lock, depth 0 or infinity, refresh; a new name becomes an empty file | 64 locks (503); 600 s if not said, at most 3600 s; `owner` up to 1024 bytes |
| `UNLOCK` | gives a lock back | |

- `Destination` is a path or an `http` URL of this host; another host is 502.
- `If-Match`, `If-None-Match` (also `*`) and `If` with tokens, `ETag`s and `Not`
  are honoured.
- A request body in XML has at most 64 KiB, 16 levels, 512 elements, names of
  128 bytes and 32 attributes; no DTD, and only the five entities and character
  references.
- A request head has at most 4096 bytes and 48 headers. Four files move at a
  time (503), a `COPY` or a `MOVE` across being one. One request per
  connection.

## Properties

`resourcetype`, `getcontentlength`, `getcontenttype`, `getetag`,
`getlastmodified`, `creationdate`, `displayname`, `supportedlock`,
`lockdiscovery`, and on folders, when named, `quota-available-bytes` and
`quota-used-bytes`. The quota is that of the storage the folder is on: the
memory, or the USB disk.

**The Mac's own client is not told the quota** (`User-Agent: WebDAVFS/`). Told
how much is free, its mount stops for about 90 s before the first listing
(macOS 26.6; seen with a minimal server of another kind too). Not told, it
mounts in 0.2 s. The Mac then shows 0 bytes free; Finder and `cp` still copy.
A file that does not fit is refused with 507.

**Times are not real.** The phone has no clock. A file's time is some day of
the first half of 2026, taken from its version, so that it changes when the file
does. Times that a client sets are not kept.

`ETag` holds the version, the size and a number of this boot.

## Names

UTF-8, percent-encoded in URLs; no `\`, `:` or control character; a part at
most 255 bytes, a path 1024 bytes and 16 parts. Names are not normalised: macOS
sends accents decomposed (NFD), and another client's composed name is another
file.

**On the `USB disk` folder** the names are FAT's: besides the above, no
`"*<>?|`, and no dot or space at the end (400). Case is ignored, so `foo` and
`Foo` are one file, and a `MOVE` from one to the other renames it (see
[STORAGE.md](STORAGE.md)).

## Locks

A lock holds against `PUT`, `DELETE`, `MKCOL`, `COPY` onto, `MOVE` and
`PROPPATCH`, also below a locked folder, and is checked again when a long
transfer ends. On the USB disk a lock holds under every spelling of the case,
but not under a file's short 8.3 name. Locks are WebDAV's alone: the web page, its file API and a
computer at the USB disk do not ask. A lock goes with its file, and all of them
go when the volume goes away or the phone restarts.

## Moving across

Within the memory and within the USB disk, `MOVE` renames. From one to the other
it copies:

- The source is removed only when the target is complete. A failure, a client
  that leaves, or a change in the source (423) keeps the source and leaves
  nothing of the copy.
- On the disk, a change gives a new version to the entry, its folder and, for a renamed folder, all in it. A name with `~`
  gets one with every change, because it may be a short 8.3 name.
  A download, copy or move of one of these that runs meanwhile is cut or
  refused (423), and has to be tried again.
- The answer comes when all is done. How long clients wait for a large one is
  not tested.

## What was tried (macOS 26, a test server on the same Mac)

The server is `cargo run --release -p web-chat --example dav_server`, then
`http://127.0.0.1:8017/dav/` with the password 314159. It carries each TCP
connection to the real server code and renames the `Host` on the way. It says
nothing about speed on the phone.

| Client | Result |
|---|---|
| `curl` 8.7 | every method above; 401 without the code |
| `mount_webdav`, memory | `cp`, `mv`, `rm`, `mkdir`, `cp -R` and back of a tree with spaces, `&`, `<`, `%`, quotes, accents and an emoji; 200 MB compared by SHA-256. macOS adds its `._name` files: they are ordinary files here and count in the room |
| `mount_webdav`, USB disk | "untitled folder" made and renamed; `cp -R` of such a tree (without `<`) onto the disk; `mv` of it within the disk, off it and back; `rm -r`; a new spelling of a file's and an empty folder's name; 50 MB onto the disk, off it and back, compared by SHA-256 |
| litmus 0.13 (in Docker), on `/dav/` and on `/dav/USB%20disk/` | on each: `basic` 16/16, `copymove` 13/13, `http` 4/4, `locks` 38/41, `props` 11/14 with 16 skipped. All six failures are `PROPPATCH` of a property the client made up, which is refused because nothing would keep it |
| Finder's own window | not tried |
| Windows, davfs2, cadaver | not tried. Windows sets file times with `PROPPATCH` after a copy; whether it minds the 403 is not known |

**macOS and a new spelling of a folder.** The mount does not know that the disk
ignores case. To rename `dir` to `DIR` when it has files, `mv` takes `DIR` for
another folder, and macOS itself answers "Directory not empty" without asking
the phone. Rename it in two steps, or in the web page.

To mount without a dialog, `mount_webdav -i -S` asks for name and password on
the terminal, where `expect` can answer.
