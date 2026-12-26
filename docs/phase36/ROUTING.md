# Routing

Status: **VERIFIED ON HOST** only.

One interface, one subnet, at most one default route. The phone does not forward packets and is not a router.

| Destination of `connect` | Without a gateway | With a gateway |
| --- | --- | --- |
| in the phone's subnet | direct (ARP) | direct (ARP) |
| elsewhere | `Unreachable` | by the gateway |
| the phone itself, loopback, multicast, broadcast, port 0 | `BadEndpoint` | `BadEndpoint` |

The standalone role has no gateway and no name server, so only the computer (192.168.77.2) can be connected to.

A gateway from DHCP is used only if it is another host's address inside the leased subnet; otherwise the state is
`Degraded` with the fault `bad_gateway`.

## At a change

| Event | Route and name servers | DNS cache and lookups | Connections out | Connections to the page |
| --- | --- | --- | --- | --- |
| link down (client, static) | dropped, with the address | dropped | fail `LinkLost` | dropped |
| link down (standalone) | none to drop | dropped | fail `LinkLost` | left to time out, as before |
| lease lost or expired | dropped, with the address | dropped | fail `NetworkChanged` | dropped |
| lease with other values | replaced | dropped | fail `NetworkChanged` | dropped if the address changed |
| renewal with the same values | kept | kept | kept | kept |

Dropped sockets are removed without a reset: there may be no way to send one.

## The page on a network

The server answers on the phone's current address. `Host` must be that address, with or without `:80`, and a change
needs an `Origin` of the same, as before. **In the `client` and `static` roles everyone on that network can reach the
page.** Only the code on the phone's screen protects it (six digits; five wrong ones pause every caller for 60 s), and
the traffic, the code included, is plain HTTP.

## The `helper` role

`bmllm.net_role=helper` keeps the phone's own network (192.168.77.1, and 192.168.77.2 for the computer) and names the computer
as name server and gateway. A program on the computer, such as `tools/phase36/relay.py`, answers the names it allows with its own
address and passes the encrypted bytes on. Nothing in the computer's network settings changes, and the phone still checks the
real server's certificate. Without such a program, lookups fail with a timeout. The way out is HOST-ASSISTED.
