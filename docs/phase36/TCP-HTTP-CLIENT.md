# Phase 36.5: the HTTP client (`crates/net-http`)

Status: VERIFIED ON HOST. Nothing here has run on the phone. It has no TCP of its own: the caller moves bytes between a
connection (plain, or through `net-tls`) and the state machine, and gives it the time.

## Use

```rust
let request = Request::get(Url::parse("https://host/path")?);
let mut exchange = Exchange::new(&request)?;
// send exchange.to_send(), then exchange.sent(n)
// for bytes received: exchange.feed(&bytes) -> (consumed, Event::Head | Body(&[u8]) | End)
// when the connection ends: exchange.closed()
```

Call `feed` with the rest until it takes nothing and tells nothing. A body is never kept: `Body` borrows from what was fed.
One exchange per connection (`Connection: close`).

## What is refused

- Addresses: other schemes than `http` and `https`, user names, IPv6, spaces, control characters, non-ASCII, `\`, more
  than 8192 bytes, and numeric hosts other than a plain dotted quad.
- Requests: CR, LF, NUL and other control characters in headers; setting `Host`, `Content-Length`,
  `Transfer-Encoding` or `Connection`.
- Responses: bare CR or LF in the head, folded lines, a space before the colon, both `Content-Length` and
  `Transfer-Encoding`, lengths that differ, any coding but a single `chunked`, a compressed body that was not asked for,
  101, more than 8 interim responses, anything but CRLF in chunks.
- Redirects: more than 5, loops, https to http, to plain http anywhere but a private, link-local or loopback IPv4
  address written as one (all three are `RedirectFault::Downgrade`), sending a POST or PUT again unless told (303 becomes GET). Secret
  headers are dropped when scheme, host or port changes.

## Limits

| Constant | Value |
| --- | --- |
| `url::MAX_URL` | 8192 |
| `request::MAX_HEADERS`, `MAX_HEADER_VALUE`, `MAX_REQUEST_HEAD` | 32, 8 KiB, 16 KiB |
| `request::MAX_WHOLE_BODY`; `exchange::MAX_SEND_PIECE` | 16 MiB; 16 KiB |
| `head::MAX_HEAD`, `MAX_RESPONSE_HEADERS` | 32 KiB, 100 |
| Chunk size line; all trailers | 1024, 8 KiB |
| `Timeouts` default: connect, first byte, between bytes | 15 s, 30 s, 30 s |
| `Retry` default: tries, pauses, most `Retry-After` | 5, 1 s doubling to 30 s, 120 s |

Only GET and HEAD are retried, after a lookup that failed (`Name`; not `NoSuchName`), refusal, timeout, no network, interruption, 408, 429, 500, 502, 503 and 504.

## Not done

Keep-alive, proxies, cookies, unpacking compressed bodies, `Expect: 100-continue`, IPv6.
