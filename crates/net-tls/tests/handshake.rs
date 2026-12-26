//! A real `rustls` server in this process, with certificates made here, talking
//! to the client over every split of the bytes.

use std::io::{Read, Write};
use std::sync::Arc;

use net_tls::{Error, NoRandom, Random, Received, Roots, TlsClient};
use rcgen::{
    date_time_ymd, BasicConstraints, CertificateParams, CertifiedIssuer, IsCa, KeyPair,
    KeyUsagePurpose,
};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use rustls::server::{ClientHello, ResolvesServerCert};
use rustls::sign::CertifiedKey;
use rustls::{ServerConfig, ServerConnection, SupportedProtocolVersion};

/// 2033-05-18.
const NOW: u64 = 2_000_000_000;
const HOST: &str = "test.example";

/// Not random: the tests only need bytes that differ.
struct Bytes(u64);
impl Random for Bytes {
    fn fill(&mut self, out: &mut [u8]) -> Result<(), NoRandom> {
        for byte in out {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            *byte = (self.0 >> 56) as u8;
        }
        Ok(())
    }
}

struct Broken;
impl Random for Broken {
    fn fill(&mut self, _: &mut [u8]) -> Result<(), NoRandom> {
        Err(NoRandom)
    }
}

struct Authority(CertifiedIssuer<'static, KeyPair>);

fn authority() -> Authority {
    let mut params = CertificateParams::new(Vec::new()).unwrap();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![KeyUsagePurpose::KeyCertSign];
    params.not_before = date_time_ymd(2000, 1, 1);
    params.not_after = date_time_ymd(2100, 1, 1);
    Authority(CertifiedIssuer::self_signed(params, KeyPair::generate().unwrap()).unwrap())
}

impl Authority {
    fn roots(&self) -> Roots {
        Roots::from_der(&[self.0.der()]).unwrap()
    }
}

fn leaf(name: &str, years: (i32, i32)) -> (CertificateParams, KeyPair) {
    let mut params = CertificateParams::new(vec![name.into()]).unwrap();
    params.not_before = date_time_ymd(years.0, 1, 1);
    params.not_after = date_time_ymd(years.1, 1, 1);
    (params, KeyPair::generate().unwrap())
}

type Identity = (CertificateDer<'static>, PrivateKeyDer<'static>);

fn key_der(key: &KeyPair) -> PrivateKeyDer<'static> {
    PrivatePkcs8KeyDer::from(key.serialize_der()).into()
}

fn issue(ca: &Authority, name: &str, years: (i32, i32)) -> Identity {
    let (params, key) = leaf(name, years);
    let cert = params.signed_by(&key, &ca.0).unwrap();
    (cert.der().clone(), key_der(&key))
}

fn server_provider() -> rustls::crypto::CryptoProvider {
    #[allow(deprecated)]
    rustls::crypto::ring::default_provider()
}

fn config(identity: Identity, versions: &[&'static SupportedProtocolVersion]) -> ServerConfig {
    let mut config = ServerConfig::builder_with_provider(Arc::new(server_provider()))
        .with_protocol_versions(versions)
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![identity.0], identity.1)
        .unwrap();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    config
}

const BOTH: &[&SupportedProtocolVersion] = &[&rustls::version::TLS13, &rustls::version::TLS12];

struct Pair {
    client: TlsClient,
    server: ServerConnection,
    /// The most bytes moved at once, each way.
    step: usize,
    /// Alter the byte at this offset of the server's stream.
    damage: Option<usize>,
    from_server: usize,
    heard: Vec<u8>,
}

impl Pair {
    fn new(roots: &Roots, config: ServerConfig, step: usize) -> Pair {
        Pair {
            client: TlsClient::new(HOST, roots, Some(NOW), &mut Bytes(1)).unwrap(),
            server: ServerConnection::new(Arc::new(config)).unwrap(),
            step,
            damage: None,
            from_server: 0,
            heard: Vec::new(),
        }
    }

    /// Carry bytes both ways until neither side has any.
    fn run(&mut self) -> Result<(), Error> {
        loop {
            let mut moved = false;
            let mut chunk = vec![0; self.step];
            let n = self.client.take_cipher(&mut chunk);
            let mut bytes = &chunk[..n];
            while !bytes.is_empty() {
                moved = true;
                self.server.read_tls(&mut bytes).unwrap();
                // A server refusing us still has an alert to send.
                if self.server.process_new_packets().is_err() {
                    break;
                }
                let mut heard = Vec::new();
                let _ = self.server.reader().read_to_end(&mut heard);
                self.heard.extend(heard);
            }

            let mut wire = Vec::new();
            while self.server.wants_write() {
                self.server.write_tls(&mut wire).unwrap();
            }
            if let Some(at) = self.damage {
                if let Some(i) = at.checked_sub(self.from_server) {
                    if let Some(byte) = wire.get_mut(i) {
                        *byte ^= 1;
                    }
                }
            }
            self.from_server += wire.len();
            for part in wire.chunks(self.step) {
                moved = true;
                let taken = self.client.feed_cipher(part)?;
                assert_eq!(taken, part.len());
            }
            if let Some(error) = self.client.error() {
                return Err(error);
            }
            if !moved {
                return Ok(());
            }
        }
    }

    fn read_all(&mut self) -> (Vec<u8>, Result<Received, Error>) {
        let mut all = Vec::new();
        let mut buffer = [0; 1000];
        loop {
            match self.client.receive_plain(&mut buffer) {
                Ok(Received::Data(n)) => all.extend_from_slice(&buffer[..n]),
                other => return (all, other),
            }
        }
    }

    fn server_says(&mut self, text: &[u8]) {
        self.server.writer().write_all(text).unwrap();
    }
}

fn good(step: usize, versions: &[&'static SupportedProtocolVersion]) -> Pair {
    let ca = authority();
    let identity = issue(&ca, HOST, (2030, 2040));
    let mut pair = Pair::new(&ca.roots(), config(identity, versions), step);
    pair.run().unwrap();
    assert!(pair.client.is_connected());
    pair
}

fn exchange(mut pair: Pair) {
    assert_eq!(pair.client.send_plain(b"question"), Ok(8));
    pair.run().unwrap();
    assert_eq!(pair.heard, b"question");

    pair.server_says(b"answer");
    pair.server.send_close_notify();
    pair.run().unwrap();
    let (all, end) = pair.read_all();
    assert_eq!((all.as_slice(), end), (&b"answer"[..], Ok(Received::End)));
    assert_eq!(pair.server.alpn_protocol(), Some(&b"http/1.1"[..]));
    assert_eq!(pair.server.server_name(), Some(HOST));

    // A transport that ends after close_notify is a clean end.
    pair.client.transport_ended();
    assert_eq!(pair.client.error(), None);
    pair.client.close();
    assert_eq!(pair.client.send_plain(b"more"), Err(Error::Closed));
}

#[test]
fn tls13_over_any_split() {
    for step in [1, 2, 5, 7, 100, 1000, 1 << 16] {
        let pair = good(step, BOTH);
        assert_eq!(
            pair.server.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_3)
        );
        exchange(pair);
    }
}

#[test]
fn tls12_over_any_split() {
    for step in [1, 7, 1000, 1 << 16] {
        let pair = good(step, &[&rustls::version::TLS12]);
        assert_eq!(
            pair.server.protocol_version(),
            Some(rustls::ProtocolVersion::TLSv1_2)
        );
        exchange(pair);
    }
}

#[test]
fn large_bodies_both_ways_with_bounded_buffers() {
    let mut pair = good(1 << 16, BOTH);
    let body: Vec<u8> = (0..1_000_000u32).map(|i| i as u8).collect();

    let mut sent = 0;
    while sent < body.len() {
        let n = pair.client.send_plain(&body[sent..]).unwrap();
        assert!(n <= net_tls::RECORD_MAX);
        sent += n;
        pair.run().unwrap();
    }
    assert_eq!(pair.heard, body);

    // Without reading, the client stops taking bytes.
    pair.server.set_buffer_limit(None);
    pair.server_says(&body);
    let mut wire = Vec::new();
    while pair.server.wants_write() {
        pair.server.write_tls(&mut wire).unwrap();
    }
    let mut taken = pair.client.feed_cipher(&wire).unwrap();
    assert!(taken < wire.len());
    assert!(taken <= net_tls::PLAIN_MAX + 2 * net_tls::INCOMING_MAX);
    assert_eq!(pair.client.feed_cipher(&wire[taken..]), Ok(0));

    let mut got = Vec::new();
    loop {
        got.extend(pair.read_all().0);
        if taken == wire.len() {
            break;
        }
        taken += pair.client.feed_cipher(&wire[taken..]).unwrap();
    }
    assert_eq!(got, body);
}

#[test]
fn nothing_is_sent_during_the_handshake() {
    let ca = authority();
    let mut client = TlsClient::new(HOST, &ca.roots(), Some(NOW), &mut Bytes(1)).unwrap();
    assert!(!client.is_connected());
    assert_eq!(client.send_plain(b"secret"), Ok(0));
    assert_eq!(client.receive_plain(&mut [0; 8]), Ok(Received::Nothing));
}

/// The handshake with this server certificate fails, and stays failed.
fn refused(roots: &Roots, config: ServerConfig) -> Error {
    let mut pair = Pair::new(roots, config, 1 << 16);
    let error = pair.run().unwrap_err();
    assert!(!pair.client.is_connected());
    assert_eq!(pair.client.send_plain(b"x"), Err(error));
    assert_eq!(pair.client.receive_plain(&mut [0; 8]), Err(error));
    assert_eq!(pair.client.feed_cipher(b"x"), Err(error));
    // The alert that tells the server why.
    assert!(pair.client.take_cipher(&mut [0; 64]) > 0);
    error
}

fn refused_leaf(name: &str, years: (i32, i32)) -> Error {
    let ca = authority();
    refused(&ca.roots(), config(issue(&ca, name, years), BOTH))
}

#[test]
fn an_expired_certificate_is_refused() {
    assert_eq!(refused_leaf(HOST, (2020, 2021)), Error::Expired);
}

#[test]
fn a_certificate_from_the_future_is_refused() {
    assert_eq!(refused_leaf(HOST, (2050, 2060)), Error::NotYetValid);
}

#[test]
fn a_certificate_for_another_name_is_refused() {
    assert_eq!(
        refused_leaf("other.example", (2030, 2040)),
        Error::WrongName
    );
}

#[test]
fn an_unknown_root_is_refused() {
    let identity = issue(&authority(), HOST, (2030, 2040));
    let error = refused(&authority().roots(), config(identity, BOTH));
    // Both roots have rcgen's default name, so the signature is what differs.
    assert!(matches!(error, Error::UnknownIssuer | Error::BadSignature));

    // The built-in roots do not know a private authority either.
    let identity = issue(&authority(), HOST, (2030, 2040));
    let error = refused(&Roots::mozilla(), config(identity, BOTH));
    assert_eq!(error, Error::UnknownIssuer);
}

#[test]
fn a_self_signed_certificate_is_refused() {
    let (params, key) = leaf(HOST, (2030, 2040));
    let cert = params.self_signed(&key).unwrap();
    let identity = (cert.der().clone(), key_der(&key));
    let error = refused(&authority().roots(), config(identity, BOTH));
    assert!(matches!(error, Error::UnknownIssuer | Error::BadSignature));
}

#[derive(Debug)]
struct Fixed(Arc<CertifiedKey>);
impl ResolvesServerCert for Fixed {
    fn resolve(&self, _: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        Some(self.0.clone())
    }
}

/// A server that shows a good certificate without holding its key.
#[test]
fn a_bad_handshake_signature_is_refused() {
    let ca = authority();
    let (cert, _) = issue(&ca, HOST, (2030, 2040));
    let other = key_der(&KeyPair::generate().unwrap());
    let key = rustls::crypto::ring::sign::any_supported_type(&other).unwrap();
    for version in BOTH {
        let config = ServerConfig::builder_with_provider(Arc::new(server_provider()))
            .with_protocol_versions(&[version])
            .unwrap()
            .with_no_client_auth()
            .with_cert_resolver(Arc::new(Fixed(Arc::new(CertifiedKey::new(
                vec![cert.clone()],
                key.clone(),
            )))));
        assert_eq!(refused(&ca.roots(), config), Error::BadSignature);
    }
}

#[test]
fn a_changed_byte_is_refused() {
    for versions in [BOTH, &[&rustls::version::TLS12]] {
        // Any byte of the handshake, past the first record's header.
        let ca = authority();
        let roots = ca.roots();
        let length = good(1 << 16, versions).from_server;
        for at in (6..length.min(900)).step_by(37) {
            let identity = issue(&ca, HOST, (2030, 2040));
            let mut pair = Pair::new(&roots, config(identity, versions), 1 << 16);
            pair.damage = Some(at);
            let result = pair.run();
            assert!(result.is_err() || !pair.client.is_connected(), "byte {at}");
        }

        // A byte of application data.
        let mut pair = good(1 << 16, versions);
        pair.damage = Some(pair.from_server + 8);
        pair.server_says(b"answer");
        assert_eq!(pair.run(), Err(Error::BadRecord));
        assert_eq!(pair.read_all(), (Vec::new(), Err(Error::BadRecord)));
    }
}

#[test]
fn a_cut_stream_is_not_a_clean_end() {
    for versions in [BOTH, &[&rustls::version::TLS12]] {
        let mut pair = good(1 << 16, versions);
        pair.server_says(b"half an ans");
        pair.run().unwrap();
        pair.client.transport_ended();
        let (all, end) = pair.read_all();
        assert_eq!(all, b"half an ans");
        assert_eq!(end, Err(Error::Truncated));
    }

    // Cut in the middle of a record, and in the middle of the handshake.
    let mut pair = good(1 << 16, BOTH);
    pair.server_says(b"never finished");
    let mut wire = Vec::new();
    pair.server.write_tls(&mut wire).unwrap();
    pair.client.feed_cipher(&wire[..wire.len() - 1]).unwrap();
    pair.client.transport_ended();
    assert_eq!(pair.read_all(), (Vec::new(), Err(Error::Truncated)));

    let ca = authority();
    let mut client = TlsClient::new(HOST, &ca.roots(), Some(NOW), &mut Bytes(1)).unwrap();
    client.transport_ended();
    assert_eq!(client.error(), Some(Error::Truncated));
}

/// `rustls` cannot serve TLS 1.1, so this is its ServerHello written out.
#[test]
fn a_tls11_server_is_refused() {
    let ca = authority();
    let mut client = TlsClient::new(HOST, &ca.roots(), Some(NOW), &mut Bytes(1)).unwrap();
    let mut hello = vec![2, 0, 0, 38, 3, 2];
    hello.extend([7; 32]); // random
    hello.extend([0, 0xc0, 0x13, 0]); // no session, ECDHE-RSA-AES128-SHA, no compression
    let mut record = vec![22, 3, 2, 0, hello.len() as u8];
    record.extend(hello);
    assert_eq!(client.feed_cipher(&record), Err(Error::Protocol));
}

#[test]
fn garbage_and_alerts_are_protocol_errors() {
    let ca = authority();
    for bytes in [
        &b"HTTP/1.1 400 Bad Request\r\n\r\n"[..],
        &[21, 3, 3, 0, 2, 2, 70],
        &[22, 3, 3, 0xff, 0xff, 0],
        // Two bad records at once: only the first is looked at.
        &[21, 3, 3, 0, 1, 2, 21, 3, 3, 0, 1, 2],
        &[22, 3, 3, 0, 4, 99, 0, 0, 0, 22, 3, 3, 0, 4, 99, 0, 0, 0],
    ] {
        let mut client = TlsClient::new(HOST, &ca.roots(), Some(NOW), &mut Bytes(1)).unwrap();
        assert_eq!(client.feed_cipher(bytes), Err(Error::Protocol));
    }
}

/// Only X25519 is offered; see `HTTPS.md`.
#[test]
fn a_server_without_x25519_is_refused() {
    let ca = authority();
    let mut provider = server_provider();
    provider.kx_groups = vec![rustls::crypto::ring::kx_group::SECP256R1];
    let identity = issue(&ca, HOST, (2030, 2040));
    let config = ServerConfig::builder_with_provider(Arc::new(provider))
        .with_protocol_versions(BOTH)
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![identity.0], identity.1)
        .unwrap();
    let mut pair = Pair::new(&ca.roots(), config, 1 << 16);
    assert_eq!(pair.run(), Err(Error::Protocol));
}

/// Pseudo-random bytes must end in an error or a wait, never a panic.
#[test]
fn noise_never_panics() {
    let ca = authority();
    let roots = ca.roots();
    let mut noise = Bytes(99);
    for round in 0..2000 {
        let mut client = TlsClient::new(HOST, &roots, Some(NOW), &mut Bytes(1)).unwrap();
        let mut bytes = vec![0; 1 + round % 300];
        noise.fill(&mut bytes).unwrap();
        // Half of them look like a record, so the parser goes further.
        if round % 2 == 0 && bytes.len() > 5 {
            let body = (bytes.len() - 5) as u16;
            bytes[..3].copy_from_slice(&[22, 3, 3]);
            bytes[3..5].copy_from_slice(&body.to_be_bytes());
            bytes[5] = 2;
        }
        let _ = client.feed_cipher(&bytes);
        client.transport_ended();
        assert!(client.error().is_some());
    }
}

#[test]
fn without_time_or_randomness_there_is_no_connection() {
    let roots = authority().roots();
    let new = |host, time, random: &mut dyn Random| {
        TlsClient::new(host, &roots, time, random).map(|_| ())
    };
    assert_eq!(new(HOST, None, &mut Bytes(1)), Err(Error::NoTime));
    assert_eq!(new(HOST, Some(NOW), &mut Broken), Err(Error::NoRandom));
    assert_eq!(new("a b", Some(NOW), &mut Bytes(1)), Err(Error::BadHost));
    assert_eq!(Roots::from_der(&[]).unwrap_err(), Error::BadRoot);
    assert_eq!(Roots::from_der(&[b"junk"]).unwrap_err(), Error::BadRoot);
    assert!(Roots::mozilla().len() > 100);
}

#[test]
fn debug_output_holds_no_data() {
    let mut pair = good(1 << 16, BOTH);
    pair.server_says(b"private");
    pair.run().unwrap();
    let text = format!("{:?}", pair.client);
    assert_eq!(
        text,
        "TlsClient { connected: true, peer_closed: false, error: None, .. }"
    );
}
