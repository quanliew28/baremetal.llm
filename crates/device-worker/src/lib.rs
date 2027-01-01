//! One device of several that work together: answers a host's requests with a
//! model, or with some of its layers (`tools/devices/README.md`).
//!
//! The same code runs on bare metal and as a program under Android and macOS;
//! only the [`Device`] differs. A device keeps one conversation at a time.

#![no_std]
extern crate alloc;

pub mod frame;

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use compute::Backend;
use frame::Reader;
use inference_core::chat::{
    detect_qwen35, end_of_turn_token, qwen35_is_stop_token, qwen35_turn_tokens, user_turn_tokens,
    ChatTemplate,
};
use inference_core::{InferenceError, Model, Session, SessionOptions, ShardRows};
use model_format::{Gguf, MetaValue};
use platform_api::WorkerPool;
use tokenizer::Tokenizer;

/// What the host asks; the answer has the same kind.
pub mod kind {
    /// What the device is and how it does, as `name=value` words.
    pub const INFO: u8 = 1;
    /// Forgets the conversation, or all after a position (4 bytes).
    pub const REWIND: u8 = 2;
    /// Longest reply (4 bytes) and a question: [`PART`]s, then this kind with
    /// `name=value` words.
    pub const ASK: u8 = 3;
    /// Some bytes of a reply's text.
    pub const PART: u8 = 4;
    /// A question's text: the tokens of the turn.
    pub const TOKENS: u8 = 5;
    /// Tokens: their text.
    pub const TEXT: u8 = 6;
    /// Runs the layers for some positions. Position, how many, what comes in
    /// (0: tokens, 1: rows) and what goes out (0: rows, 1: the likeliest next
    /// token, its logits' CRC-32 and whether it ends the reply); then the
    /// tokens or rows. The answer starts with position, count and
    /// microseconds.
    pub const STEP: u8 = 7;
    /// Sends the payload back.
    pub const ECHO: u8 = 8;
    /// Back to the device's own system; no answer where that works.
    pub const RESTART: u8 = 9;
    /// To a device that waits for its model: the file's length (4 bytes), and
    /// then its bytes in pieces. Each is answered with how many bytes are there.
    pub const MODEL: u8 = 10;
    /// Why something could not be done.
    pub const ERROR: u8 = 255;
}

/// Where a worker runs.
pub trait Device {
    /// Bytes from the host that are there already; how many.
    fn read(&mut self, out: &mut [u8]) -> usize;
    /// Whether the host is gone for good.
    fn is_closed(&self) -> bool;
    /// Called while there is nothing to do.
    fn rest(&mut self);
    fn write(&mut self, bytes: &[u8]);
    fn now_us(&self) -> u64;
    /// More `name=value` words for [`kind::INFO`], such as `temp_mc=41000`.
    fn facts(&self, out: &mut String);
    /// False when it is too hot to go on.
    fn may_work(&mut self) -> bool;
    /// Ends this and starts the device's own system, if it can.
    fn restart(&mut self) {}
}

/// A model as the worker needs it.
#[derive(Debug)]
pub struct Loaded<'m, 'a> {
    pub model: &'m Model<'a>,
    pub tokenizer: &'m Tokenizer,
    pub name: &'m str,
    qwen: bool,
    template: ChatTemplate,
}

impl<'m, 'a> Loaded<'m, 'a> {
    pub fn new(gguf: &Gguf<'a>, model: &'m Model<'a>, tokenizer: &'m Tokenizer) -> Self
    where
        'a: 'm,
    {
        let text = |key| match gguf.get(key) {
            Some(MetaValue::Str(s)) => Some(s),
            _ => None,
        };
        let template = text("tokenizer.chat_template");
        Self {
            model,
            tokenizer,
            name: text("general.name").unwrap_or("model"),
            qwen: detect_qwen35(model.is_qwen35(), template),
            template: ChatTemplate::detect(template),
        }
    }

    fn turn(&self, text: &str) -> Vec<u32> {
        if self.qwen {
            qwen35_turn_tokens(self.tokenizer, text, false)
        } else {
            user_turn_tokens(self.template, self.tokenizer, text, true)
        }
    }

    fn ends(&self, token: u32) -> bool {
        self.tokenizer.eos == Some(token)
            || end_of_turn_token(self.template, self.tokenizer) == Some(token)
            || self.qwen && qwen35_is_stop_token(self.tokenizer, token)
    }
}

/// Waits for a model from the host. `make` gives the memory for one of that
/// length; `None` when the host is gone.
pub fn receive<M: AsMut<[u8]>>(
    device: &mut dyn Device,
    make: impl Fn(usize) -> Option<M>,
) -> Option<M> {
    let mut reader = Reader::default();
    let mut bytes = [0; 1024];
    let mut room: Option<M> = None;
    let mut there = 0;
    let answer = |device: &mut dyn Device, kind: u8, payload: &[u8]| {
        let (mut frame, mut wire) = (Vec::new(), Vec::new());
        frame::write(kind, payload, &mut frame);
        frame::stuff(&frame, &mut wire);
        device.write(&wire);
    };
    while !device.is_closed() {
        let n = device.read(&mut bytes);
        if n == 0 {
            device.rest();
        }
        for byte in &bytes[..n] {
            let payload = match reader.push(*byte) {
                None => continue,
                Some(Err(())) => {
                    answer(device, kind::ERROR, b"damaged request");
                    continue;
                }
                Some(Ok(kind::MODEL)) => reader.payload(),
                Some(Ok(kind::INFO)) => {
                    answer(device, kind::INFO, b"model=none name=");
                    continue;
                }
                Some(Ok(kind::RESTART)) => {
                    device.restart();
                    continue;
                }
                Some(Ok(_)) => {
                    answer(device, kind::ERROR, b"no model yet");
                    continue;
                }
            };
            let Some(space) = &mut room else {
                there = 0;
                room = word(payload, 0).ok().and_then(|len| make(len as usize));
                match room {
                    Some(_) => answer(device, kind::MODEL, &[0; 4]),
                    None => answer(device, kind::ERROR, b"no memory for this model"),
                }
                continue;
            };
            let space = space.as_mut();
            let Some(to) = space.get_mut(there..there + payload.len()) else {
                answer(device, kind::ERROR, b"more than the model's length");
                continue;
            };
            to.copy_from_slice(payload);
            there += payload.len();
            answer(device, kind::MODEL, &(there as u32).to_le_bytes());
            if there == space.len() {
                return room;
            }
        }
    }
    None
}

struct Bad(String);

impl From<InferenceError> for Bad {
    fn from(e: InferenceError) -> Self {
        Self(format!("{e:?}"))
    }
}

impl From<&str> for Bad {
    fn from(e: &str) -> Self {
        Self(e.to_string())
    }
}

fn word(payload: &[u8], i: usize) -> Result<u32, Bad> {
    let bytes = payload.get(4 * i..4 * i + 4).ok_or("short request")?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

struct Worker<'w, 'm, 'a> {
    loaded: &'w Loaded<'m, 'a>,
    session: Session<'m, 'a>,
    batch: usize,
    context: usize,
    backend: &'w dyn Backend,
    pool: &'w dyn WorkerPool,
    out: Vec<u8>,
    frame: Vec<u8>,
    wire: Vec<u8>,
    rows: Vec<f32>,
}

/// Answers the host until it is gone.
pub fn serve(
    device: &mut dyn Device,
    loaded: &Loaded<'_, '_>,
    options: SessionOptions,
    batch: usize,
    backend: &dyn Backend,
    pool: &dyn WorkerPool,
) -> Result<(), InferenceError> {
    let context = options.context_len;
    let mut worker = Worker {
        session: Session::new_with_prefill_batch(loaded.model, options, batch)?,
        loaded,
        batch,
        context,
        backend,
        pool,
        out: Vec::new(),
        frame: Vec::new(),
        wire: Vec::new(),
        rows: Vec::new(),
    };
    let mut reader = Reader::default();
    let mut bytes = [0; 1024];
    while !device.is_closed() {
        let n = device.read(&mut bytes);
        if n == 0 {
            device.rest();
        }
        for byte in &bytes[..n] {
            let answer = match reader.push(*byte) {
                None => continue,
                Some(Err(())) => Err("damaged request".into()),
                Some(Ok(kind)) => {
                    worker.out.clear();
                    worker.answer(device, kind, reader.payload()).map(|()| kind)
                }
            };
            let kind = answer.unwrap_or_else(|Bad(why)| {
                worker.out.clear();
                worker.out.extend_from_slice(why.as_bytes());
                kind::ERROR
            });
            worker.send(device, kind);
        }
    }
    Ok(())
}

impl Worker<'_, '_, '_> {
    fn send(&mut self, device: &mut dyn Device, kind: u8) {
        self.frame.clear();
        frame::write(kind, &self.out, &mut self.frame);
        self.wire.clear();
        frame::stuff(&self.frame, &mut self.wire);
        device.write(&self.wire);
    }

    fn put(&mut self, words: &[u32]) {
        for w in words {
            self.out.extend_from_slice(&w.to_le_bytes());
        }
    }

    fn answer(&mut self, device: &mut dyn Device, kind: u8, payload: &[u8]) -> Result<(), Bad> {
        let text = |bytes| core::str::from_utf8(bytes).map_err(|_| Bad::from("not text"));
        match kind {
            kind::INFO => {
                let c = &self.loaded.model.config;
                let mut info = format!(
                    "layers={} dim={} vocab={} ctx={} batch={} position={} workers={}",
                    c.n_layers,
                    c.dim,
                    c.vocab_size,
                    self.context,
                    self.batch,
                    self.session.position(),
                    self.pool.workers(),
                );
                device.facts(&mut info);
                info.push_str(" name=");
                info.push_str(self.loaded.name);
                self.out.extend_from_slice(info.as_bytes());
            }
            kind::ECHO => self.out.extend_from_slice(payload),
            kind::REWIND => {
                let keep = word(payload, 0)? as usize;
                if keep == 0 {
                    self.session.reset();
                } else if keep != self.session.position()
                    && (self.loaded.model.is_qwen35() || !self.session.truncate(keep))
                {
                    return Err("this model cannot go back there".into());
                }
                self.put(&[keep as u32]);
            }
            kind::TOKENS => {
                let tokens = self.loaded.turn(text(payload)?);
                self.put(&tokens);
            }
            kind::TEXT => {
                for i in 0..payload.len() / 4 {
                    let token = word(payload, i)?;
                    self.loaded.tokenizer.piece_bytes(token, &mut self.out);
                }
            }
            kind::STEP => self.step(device, payload)?,
            kind::ASK => {
                let most = word(payload, 0)? as usize;
                self.ask(device, most, text(&payload[4..])?)?;
            }
            kind::RESTART => {
                device.restart();
                return Err("this device does not restart".into());
            }
            _ => return Err("unknown request".into()),
        }
        Ok(())
    }

    fn step(&mut self, device: &mut dyn Device, payload: &[u8]) -> Result<(), Bad> {
        let start = device.now_us();
        let [pos, n, comes, goes] = [0, 1, 2, 3].map(|i| word(payload, i));
        let (pos, n, rows, last) = (pos?, n? as usize, comes? == 1, goes? == 1);
        if pos as usize != self.session.position() {
            return Err(Bad(format!(
                "position {pos}, but {} is next",
                self.session.position()
            )));
        }
        if !device.may_work() {
            return Err("too hot".into());
        }
        let data = &payload[16..];
        let mut hook = |_| device.may_work();
        let (session, backend, pool) = (&mut self.session, self.backend, self.pool);
        let result = if rows {
            self.rows.clear();
            let floats = data.chunks_exact(4);
            self.rows
                .extend(floats.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            if self.rows.len() != n * self.loaded.model.config.dim {
                return Err("rows of another width".into());
            }
            let rows = ShardRows::Rows(&self.rows);
            session.run_shard(rows, last, backend, pool, &mut hook)?
        } else {
            let mut tokens = [0; 256];
            let tokens = tokens.get_mut(..n).ok_or("too many tokens")?;
            for (i, t) in tokens.iter_mut().enumerate() {
                *t = word(data, i)?;
            }
            let tokens = ShardRows::Tokens(tokens);
            session.run_shard(tokens, last, backend, pool, &mut hook)?
        };
        let head = [pos, n as u32, 0];
        for w in head {
            self.out.extend_from_slice(&w.to_le_bytes());
        }
        if last {
            let mut crc = 0;
            for v in result {
                crc = frame::crc32(crc, &v.to_le_bytes());
            }
            let token = greedy(result);
            let ends = u32::from(self.loaded.ends(token));
            self.put(&[token, crc, ends]);
        } else {
            self.out.reserve(4 * result.len());
            for v in result {
                self.out.extend_from_slice(&v.to_le_bytes());
            }
        }
        let us = (device.now_us() - start) as u32;
        self.out[8..12].copy_from_slice(&us.to_le_bytes());
        Ok(())
    }

    fn ask(&mut self, device: &mut dyn Device, most: usize, text: &str) -> Result<(), Bad> {
        let start = device.now_us();
        self.session.reset();
        let turn = self.loaded.turn(text);
        let prompt = turn.len();
        let mut done = 0;
        while done < prompt {
            let n = (prompt - done).min(self.batch);
            let last = done + n == prompt;
            let chunk = ShardRows::Tokens(&turn[done..done + n]);
            let mut hook = |_| device.may_work();
            self.session
                .run_shard(chunk, last, self.backend, self.pool, &mut hook)?;
            done += n;
        }
        let read = device.now_us();
        let mut token = greedy(self.session.logits());
        let mut count = 0;
        let mut finish = "length";
        loop {
            if self.loaded.ends(token) {
                finish = "stop";
                break;
            }
            if count == most {
                break;
            }
            self.out.clear();
            self.loaded.tokenizer.piece_bytes(token, &mut self.out);
            self.send(device, kind::PART);
            count += 1;
            if count == most {
                break;
            }
            if self.session.position() == self.context {
                finish = "context";
                break;
            }
            let mut hook = |_| device.may_work();
            let next = ShardRows::Tokens(core::slice::from_ref(&token));
            token =
                greedy(
                    self.session
                        .run_shard(next, true, self.backend, self.pool, &mut hook)?,
                );
        }
        self.out.clear();
        let end = device.now_us();
        let words = format!(
            "prompt={prompt} tokens={count} finish={finish} read_us={} write_us={}",
            read - start,
            end - read
        );
        self.out.extend_from_slice(words.as_bytes());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::collections::VecDeque;
    use alloc::vec;

    struct Pipe {
        from: VecDeque<u8>,
        to: Vec<u8>,
        restarts: u32,
    }

    impl Device for Pipe {
        fn read(&mut self, out: &mut [u8]) -> usize {
            let n = out.len().min(self.from.len());
            out.iter_mut()
                .zip(self.from.drain(..n))
                .for_each(|(o, b)| *o = b);
            n
        }
        fn is_closed(&self) -> bool {
            self.from.is_empty()
        }
        fn rest(&mut self) {}
        fn write(&mut self, bytes: &[u8]) {
            self.to.extend_from_slice(bytes);
        }
        fn now_us(&self) -> u64 {
            0
        }
        fn facts(&self, _: &mut String) {}
        fn may_work(&mut self) -> bool {
            true
        }
        fn restart(&mut self) {
            self.restarts += 1;
        }
    }

    fn wire(frames: &[(u8, &[u8])]) -> VecDeque<u8> {
        let (mut plain, mut wire) = (Vec::new(), Vec::new());
        for (kind, payload) in frames {
            frame::write(*kind, payload, &mut plain);
        }
        frame::stuff(&plain, &mut wire);
        wire.into()
    }

    #[test]
    fn a_model_arrives_in_pieces_between_other_requests() {
        let mut pipe = Pipe {
            from: wire(&[
                (kind::INFO, b""),
                (kind::ASK, b"\x01\0\0\0too soon"),
                (kind::MODEL, &99u32.to_le_bytes()),
                (kind::MODEL, &5u32.to_le_bytes()),
                (kind::MODEL, b"\x1d\x1e"),
                (kind::RESTART, b""),
                (kind::MODEL, b"more than fits"),
                (kind::MODEL, b"abc"),
                (kind::INFO, b""),
            ]),
            to: Vec::new(),
            restarts: 0,
        };
        let model = receive(&mut pipe, |len| (len < 10).then(|| vec![0; len]));
        assert_eq!(model.as_deref(), Some(&b"\x1d\x1eabc"[..]));
        assert_eq!(pipe.restarts, 1);
        let mut reader = Reader::default();
        let answers: Vec<_> = pipe
            .to
            .iter()
            .filter_map(|b| Some((reader.push(*b)?.ok()?, reader.payload().to_vec())))
            .collect();
        let kinds: Vec<_> = answers.iter().map(|(kind, _)| *kind).collect();
        let (e, m) = (kind::ERROR, kind::MODEL);
        assert_eq!(kinds, [kind::INFO, e, e, m, m, e, m]);
        assert_eq!(answers[6].1, 5u32.to_le_bytes());
    }
}
