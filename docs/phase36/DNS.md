# DNS

Status: **VERIFIED ON HOST** only.

## Why not smoltcp's `socket-dns` (0.14.0)

Read in its source (`src/socket/dns.rs`, `src/wire/dns.rs`):

- the time to live of a record is parsed and not returned, so nothing can be cached by it;
- "no such name", "no address", a server's refusal and a timeout are all `Failed`;
- a server failure does not move on to the next server, and the truncated bit is not looked at;
- an alias is followed only if it comes before the address it leads to;
- one address and one server by default (more by features).

What it checks: the reply's source is port 53 of any configured server (or any sender from port 5353), the
destination port and the id match the query, one question of the same type and name. Compression pointers cannot loop:
at each jump the readable packet is cut at the target, so every jump goes further back.

So `net/dns.rs` is a small codec of our own, over smoltcp's UDP socket.

## What is checked here

- The reply comes from port 53 of the server that was asked last, to the query's own port (random, 49152 to 65535).
- The id (random), the response bit, the opcode, exactly one question with the same name (letter case aside), type A
  and class IN. Anything else is passed over and the wait goes on.
- A compression pointer must lead to before the piece of name it ends (and not into the header), so it cannot go
  round. Labels at most 63 bytes, names 255.
- At most 32 records are read, 8 addresses kept, 8 aliases followed. Records may come in any order.
- A broken record, a truncated reply or a server's refusal moves on to the next server. Four tries of 2 s in all.

Ids and ports come from SplitMix64 over the boot's seed. That is hard to guess by chance, not a secret from someone
who sees several queries. There is no DNSSEC: whoever is on the path (the router, the computer at the cable) can forge
an answer. Only verified HTTPS protects what is fetched.

## Cache

At most 32 names, each for its records' shortest time to live, at most one hour; a time of 0 is not kept. "No such
name" and "no address" are kept 10 s. Timeouts and server failures are not kept. Any change of the network clears it.

## Calls

`Net::resolve(name)` returns `Poll`: ask again after each poll. An IPv4 address as text is answered at once.
`cancel_resolve(name)` gives a lookup up.

## Looked at and not built

- **TCP fallback.** A reply over 512 bytes (no EDNS is sent) comes with the truncated bit, and the lookup fails as
  `Truncated`. The names this phone is meant to fetch from have few A records; if one does not fit in practice, EDNS(0)
  with a larger size is the smaller step, a TCP query on an outbound slot the larger.
- **IPv6.** It would need `proto-ipv6` in smoltcp, router advertisements or DHCPv6, AAAA questions, a choice between
  the two families at `connect`, and the `Host` check for bracketed addresses. The roles of the brief work on IPv4; an
  IPv6-only network does not work.
