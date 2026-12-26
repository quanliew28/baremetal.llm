//! One request to a public site, over `std::net`. Needs the internet:
//! `cargo test -p net-tls --test public -- --ignored --nocapture`

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use net_tls::{NoRandom, Random, Received, Roots, TlsClient};

struct Urandom;
impl Random for Urandom {
    fn fill(&mut self, out: &mut [u8]) -> Result<(), NoRandom> {
        std::fs::File::open("/dev/urandom")
            .and_then(|mut file| file.read_exact(out))
            .map_err(|_| NoRandom)
    }
}

#[test]
#[ignore = "needs the internet"]
fn head_of_a_public_site() {
    let host = "huggingface.co";
    let mut socket = TcpStream::connect((host, 443)).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(20)))
        .unwrap();
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();

    let start = Instant::now();
    let mut tls =
        TlsClient::new(host, &Roots::mozilla(), Some(now.as_secs()), &mut Urandom).unwrap();
    let request = format!("HEAD / HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n");
    let (mut sent, mut answer, mut connected) = (0, Vec::new(), None);
    let mut buffer = [0; 4096];
    loop {
        if tls.is_connected() && connected.is_none() {
            connected = Some(start.elapsed());
        }
        sent += tls.send_plain(&request.as_bytes()[sent..]).unwrap();
        loop {
            let n = tls.take_cipher(&mut buffer);
            if n == 0 {
                break;
            }
            socket.write_all(&buffer[..n]).unwrap();
        }
        match tls.receive_plain(&mut buffer).unwrap() {
            Received::Data(n) => answer.extend_from_slice(&buffer[..n]),
            Received::End => break,
            Received::Nothing => {
                // The headers are all a HEAD has.
                if answer.windows(4).any(|w| w == b"\r\n\r\n") {
                    break;
                }
                let n = socket.read(&mut buffer).unwrap();
                if n == 0 {
                    tls.transport_ended();
                } else {
                    assert_eq!(tls.feed_cipher(&buffer[..n]).unwrap(), n);
                }
            }
        }
    }
    let status = answer.split(|&b| b == b'\r').next().unwrap();
    println!(
        "{} (handshake with network {:?})",
        String::from_utf8_lossy(status),
        connected.unwrap()
    );
    assert!(status.starts_with(b"HTTP/1.1 "));
}
