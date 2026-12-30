# Network: the phone as server and client (brief 36.1 to 36.4)

Status: **VERIFIED ON HOST** (simulated link and router, `crates/web-chat/tests/net.rs` and `net_memory.rs`).
Nothing here has been run in emulation or on the phone.

## Parts (`crates/web-chat/src/net/`)

| File | What it does |
| --- | --- |
| `mod.rs` | `Net<L: Link>`: the smoltcp interface, addresses, route, and the calls for the other parts |
| `card.rs` | `Link`, counted bytes, and no frames while the link is down |
| `config.rs` | `Role` and the parser of the boot words |
| `dhcp.rs` | the one-address DHCP server of the standalone role |
| `state.rs` | `State` and `Fault` |
| `dns.rs`, `resolver.rs` | DNS (see [DNS.md](DNS.md)) |
| `outbound.rs` | connections out |
| `diagnostics.rs` | `Diagnostics` and the JSON of `GET /api/network` |

`Server` owns one `Net` and keeps its ten listening sockets in it. `Server::net()` gives the other parts the outbound
calls. `Server::poll` drives everything; nothing waits.

## Roles

| Boot word | Address | DHCP |
| --- | --- | --- |
| none, or `bmllm.net_role=standalone` | 192.168.77.1/24 | serves 192.168.77.2 |
| `bmllm.net_role=client` | from the lease | smoltcp's `dhcpv4` client |
| `bmllm.net_role=static` | `bmllm.net_ip=a.b.c.d/nn`, `bmllm.net_gw=`, `bmllm.net_dns=a,b` | none |

`Role::from_bootargs` refuses, with a `RoleError` that says which: unknown role, repeated word, address words without
`static`, no `net_ip`, prefix outside 1 to 30, an address no host can have, a network or broadcast address, a gateway
outside the subnet or equal to the phone, more than three name servers.

## State

`Disabled` (`set_enabled(false)`), `LinkDown` (`set_link(false)`), `Configuring`, `LocalReady` (address only),
`Routed` (address, gateway, name server), `Degraded` (only one of gateway and name server, or a refused gateway),
`Failed` (no DHCP server after 30 s, or an address that cannot be used). The client keeps asking while `Failed`.

`internet_ready()` is not a state of the network: it is true only after `mark_verified()` while `Routed`, and any
change of address, gateway, name servers, link or lease clears it.

## Limits

| What | Limit |
| --- | --- |
| Connections out | 4, each two 16 KiB buffers, over Wi-Fi 256 KiB for receiving, made at `connect` and freed at the end |
| Sent by the other side before it hears back | over the cable 4 frames (`Link::BURST`), over Wi-Fi what the buffer holds |
| Connect, idle, close | 10 s, 60 s, 10 s |
| Lookups at once, cached names | 4, 32 |
| Name servers | 3 |

A connection that failed keeps its slot until its owner calls `close` or `abort`. After the other side has closed,
there is no idle limit: the bytes wait for the owner.

The DHCP client's 1500-byte answer buffer is leaked once per `Net` (smoltcp wants a borrow that outlives the socket);
a system makes one `Net` per boot. Link changes allocate nothing that stays.

## Not done

- IPv6 (see DNS.md), address conflict detection (ARP probe), link-local addresses, a host name sent to the DHCP server.
- ICMP "unreachable" is not passed to a connection: such a destination is told as `TimedOut`. `Unreachable` means
  the phone has no network or no route.
- The kernel does not yet read the role words, report the link or show a leased address.
