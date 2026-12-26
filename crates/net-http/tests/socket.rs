//! Against a real socket, on the host only.

use net_http::{Event, Exchange, Redirects, Request, Url};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

fn serve(listener: TcpListener, answers: Vec<Vec<u8>>) {
    for answer in answers {
        let (mut stream, _) = listener.accept().unwrap();
        let mut seen = Vec::new();
        let mut byte = [0];
        while !seen.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut byte).unwrap();
            seen.push(byte[0]);
        }
        for piece in answer.chunks(7) {
            stream.write_all(piece).unwrap();
        }
    }
}

fn fetch(request: &Request) -> (u16, Vec<u8>, Exchange) {
    let port = request.url.port;
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut x = Exchange::new(request).unwrap();
    while !x.to_send().is_empty() {
        let n = stream.write(x.to_send()).unwrap();
        x.sent(n);
    }
    let mut body = Vec::new();
    let mut buf = [0; 512];
    loop {
        let n = stream.read(&mut buf).unwrap();
        if n == 0 {
            x.closed().unwrap();
            break;
        }
        let mut rest = &buf[..n];
        loop {
            let (used, event) = x.feed(rest).unwrap();
            rest = &rest[used..];
            match event {
                Some(Event::Body(piece)) => body.extend_from_slice(piece),
                None if used == 0 => break,
                _ => {}
            }
        }
        if x.is_done() {
            break;
        }
    }
    (x.head().unwrap().status, body, x)
}

#[test]
fn a_redirect_and_a_chunked_body() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let body: Vec<u8> = (0..5000u32).map(|i| i as u8).collect();
    let mut chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
    for piece in body.chunks(999) {
        chunked.extend_from_slice(format!("{:x}\r\n", piece.len()).as_bytes());
        chunked.extend_from_slice(piece);
        chunked.extend_from_slice(b"\r\n");
    }
    chunked.extend_from_slice(b"0\r\n\r\n");
    let moved = b"HTTP/1.1 302 F\r\nLocation: /there\r\nContent-Length: 0\r\n\r\n".to_vec();
    let server = thread::spawn(move || serve(listener, vec![moved, chunked]));

    let url = Url::parse(&format!("http://127.0.0.1:{port}/here")).unwrap();
    let request = Request::get(url);
    let (status, _, x) = fetch(&request);
    assert_eq!(status, 302);
    let next = Redirects::default()
        .follow(&request, x.head().unwrap())
        .unwrap();
    let (status, got, _) = fetch(&next);
    assert_eq!((status, got == body), (200, true));
    server.join().unwrap();
}
