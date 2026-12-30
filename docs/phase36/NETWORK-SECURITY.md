# Network security

Date: 2026-12-25. Covers `crates/net-tls` (see `HTTPS.md`). Other parts of phase 36 add their own sections.

## What is checked

Every connection checks the chain up to a trusted root, the certificate's dates, the host name and the handshake
signature. There is no option, feature or test hook that turns this off: the API takes no verifier and no
configuration. Tests make their own root. The tests refuse: expired, not yet valid, wrong name, unknown root,
self-signed, a wrong handshake signature, changed bytes, a cut stream, a TLS 1.1 answer.

## What is not checked

- **Revocation.** No CRL or OCSP. A stolen certificate is accepted until it expires.
- **Root distrust dates.** `webpki-roots` carries each root's name, key and name constraints only, so Mozilla's
  "distrust certificates issued after" rules are not applied. Removing a root needs a new image.
- **Roots' own dates** are not checked.
- **The date** is only as good as whoever set it. An early date makes expired certificates pass.
- **Certificate Transparency** and pinning are not used.

A download also needs its own integrity check: TLS proves which server sent it, not that the file is the intended one.

## Secrets

- `Error` variants carry no data. `Debug` of `TlsClient` shows only its state, `Roots` only a count.
- Erased on drop: the random pool, X25519 secrets, the shared secret, and this crate's buffers.
- **Not erased:** `ring`'s cipher and MAC keys, what `rustls` keeps internally, and old copies left when a buffer grows.
  Treat RAM as holding them until reset.

## Failure

No time or no randomness means no connection. The first error is kept and every later call returns it; data that was
already authenticated can still be read. Nothing is retried with weaker settings, and there is no fallback to HTTP in
this crate. Callers must not add one.

## Who can reach the phone's page

| Role (`bmllm.net_role=`) | Who is answered | Who else is there |
| --- | --- | --- |
| `standalone` (default) | the computer on the cable | nobody |
| `helper` | the computer on the cable | nobody |
| `client`, `static` | only the network's gateway | with internet sharing the gateway is the computer on the cable |
| the same with `bmllm.net_page=all` | everyone on that network who has the code | the whole network |
| Wi-Fi, with its settings page turned on at the phone | devices of the joined network, for the settings only | the whole network |

- The page is plain HTTP in every role: code, chat, sound and a typed Hugging Face token cross the cable unencrypted. With
  `bmllm.net_page=all` they cross the network so, and anyone there can keep the page locked by sending wrong codes.
- The settings page over Wi-Fi is off after every start and can be turned on only at the phone. While on, the phone announces
  itself to every address of its subnet (at most 254) once a minute. It has its own code, new each
  time, and its own count of wrong codes, so neither helps or hinders anyone on the cable. Chat, files, WebDAV, the API, keys
  and the restart are not there. It is plain HTTP: someone on that network can read the code and change settings.
- If the cable is bridged into a home network, the gateway is the router, and the computer gets no page.
- `static` without a gateway answers its whole subnet.
- Without the hardware generator the page stays off in `client` and `static`; in `standalone` the code then comes from a
  counter, and the console says so.
- A boot word that cannot be understood turns the network off: the phone never starts its DHCP server by mistake.
