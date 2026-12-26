// SPDX-License-Identifier: BSD-3-Clause-Clear
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k (htc.c, htc.h)
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2024 Qualcomm Innovation Center, Inc. All rights reserved.
// Changes Copyright 2026 The baremetal.llm contributors.

//! HTC: the thin layer on the copy engines that names endpoints for the
//! services and counts the credits of the command endpoint. Only messages and
//! numbers; the caller moves them over the pipes.

use alloc::vec::Vec;

use crate::ce::{pipes_of, service};
use crate::Error;

const HEADER: usize = 8;
/// Longest message, header and all.
const MAX_MESSAGE: usize = 4096;
const ENDPOINTS: usize = 9;

const READY: u16 = 1;
const CONNECT: u16 = 2;
const CONNECT_RESPONSE: u16 = 3;
const SETUP_COMPLETE_EX: u16 = 5;

/// Header flags.
const NEED_CREDIT_UPDATE: u8 = 1;
const TRAILER: u8 = 2;
/// Connection flag.
const NO_CREDIT_FLOW: u16 = 8;
const RECORD_CREDITS: u8 = 1;

#[derive(Clone, Copy, Debug, Default)]
struct Endpoint {
    service: u16,
    credit_flow: bool,
    credits: u32,
    sequence: u8,
    pipe: u8,
}

/// A connected service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Connection {
    pub endpoint: u8,
    /// The pipes to the chip and to the host.
    pub up: u8,
    pub down: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Received<'a> {
    Ready,
    Connected(Connection),
    /// A service's message.
    Message {
        endpoint: u8,
        data: &'a [u8],
    },
    /// Only credits, or a message this host has no use for.
    Nothing,
}

#[derive(Debug)]
pub struct Htc {
    endpoints: [Endpoint; ENDPOINTS],
    credit_total: u32,
    credit_size: u32,
    /// The service asked for and not yet answered.
    connecting: Option<u16>,
}

impl Default for Htc {
    fn default() -> Self {
        Self::new()
    }
}

fn word(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

impl Htc {
    pub fn new() -> Htc {
        let mut endpoints = [Endpoint::default(); ENDPOINTS];
        if let Some(control) = endpoints.first_mut() {
            control.service = service::CONTROL;
        }
        Htc {
            endpoints,
            credit_total: 0,
            credit_size: 0,
            connecting: None,
        }
    }

    /// The pipe to the chip of an endpoint.
    pub fn pipe(&self, endpoint: u8) -> u8 {
        self.endpoints
            .get(usize::from(endpoint))
            .map_or(0, |e| e.pipe)
    }

    /// The message with its header, if the endpoint has the credits.
    pub fn frame(&mut self, endpoint: u8, body: &[u8]) -> Result<Vec<u8>, Error> {
        let size = self.credit_size;
        let e = self
            .endpoints
            .get_mut(usize::from(endpoint))
            .filter(|e| e.service != 0)
            .ok_or(Error::State("endpoint not connected"))?;
        let total = HEADER + body.len();
        if total > MAX_MESSAGE {
            return Err(Error::State("message size"));
        }
        let mut flags = 0;
        if e.credit_flow {
            let credits = (total as u32).div_ceil(size.max(1));
            if e.credits < credits {
                return Err(Error::Full);
            }
            e.credits -= credits;
            flags = NEED_CREDIT_UPDATE;
        }
        let mut out = Vec::with_capacity(total);
        out.extend([endpoint, flags]);
        out.extend((body.len() as u16).to_le_bytes());
        // Control bytes: the second is the sequence number.
        out.extend([0, e.sequence, 0, 0]);
        e.sequence = e.sequence.wrapping_add(1);
        out.extend_from_slice(body);
        Ok(out)
    }

    /// Asks for a service; the answer is `Received::Connected`.
    pub fn connect(&mut self, svc: u16) -> Result<Vec<u8>, Error> {
        pipes_of(svc).ok_or(Error::State("unknown service"))?;
        let mut flags = 0u16;
        // Credits are only counted on the command service; its share is all of
        // them, since there is one.
        if svc == service::WMI_CONTROL {
            flags |= (self.credit_total.min(0xff) as u16) << 8;
        } else {
            flags |= NO_CREDIT_FLOW;
        }
        let mut body = Vec::new();
        body.extend(CONNECT.to_le_bytes());
        body.extend(svc.to_le_bytes());
        body.extend(flags.to_le_bytes());
        body.extend([0, 0]);
        let message = self.frame(0, &body)?;
        self.connecting = Some(svc);
        Ok(message)
    }

    /// Ends the setup, after which the services talk.
    pub fn setup_complete(&mut self) -> Result<Vec<u8>, Error> {
        let mut body = Vec::new();
        body.extend(u32::from(SETUP_COMPLETE_EX).to_le_bytes());
        // Flags (0: credit flow stays on) and bundle size.
        body.extend([0; 8]);
        self.frame(0, &body)
    }

    /// Takes one message off a pipe.
    pub fn receive<'a>(&mut self, message: &'a [u8]) -> Result<Received<'a>, Error> {
        let short = Error::Malformed("HTC header");
        let info = word(message, 0).ok_or(short)?;
        let control = word(message, 4).ok_or(short)?;
        let endpoint = info as u8;
        let flags = (info >> 8) as u8;
        let len = (info >> 16) as usize;
        if usize::from(endpoint) >= ENDPOINTS || len + HEADER > MAX_MESSAGE {
            return Err(Error::Malformed("HTC header"));
        }
        let mut data = message
            .get(HEADER..HEADER + len)
            .ok_or(Error::Malformed("HTC length"))?;
        if flags & TRAILER != 0 {
            let trailer_len = (control & 0xff) as usize;
            let split = len
                .checked_sub(trailer_len)
                .filter(|_| trailer_len >= 4)
                .ok_or(Error::Malformed("HTC trailer"))?;
            let (body, trailer) = data
                .split_at_checked(split)
                .ok_or(Error::Malformed("HTC trailer"))?;
            self.credits(trailer)?;
            data = body;
        }
        if data.is_empty() {
            return Ok(Received::Nothing);
        }
        if endpoint != 0 {
            return Ok(Received::Message { endpoint, data });
        }
        let first = word(data, 0).ok_or(Error::Malformed("HTC control"))?;
        match first as u16 {
            READY => self.ready(data),
            CONNECT_RESPONSE => self.connected(data),
            _ => Ok(Received::Nothing),
        }
    }

    fn ready<'a>(&mut self, data: &'a [u8]) -> Result<Received<'a>, Error> {
        let short = Error::Malformed("HTC ready");
        let count = word(data, 0).ok_or(short)? >> 16;
        let size = word(data, 4).ok_or(short)? & 0xffff;
        if count == 0 || size == 0 {
            return Err(Error::Malformed("HTC credits"));
        }
        // With shadow registers this chip is given one command at a time, so
        // that two writes never come back to back (ath11k).
        self.credit_total = 1;
        self.credit_size = size;
        Ok(Received::Ready)
    }

    fn connected<'a>(&mut self, data: &'a [u8]) -> Result<Received<'a>, Error> {
        let short = Error::Malformed("HTC connect response");
        let first = word(data, 0).ok_or(short)?;
        let second = word(data, 4).ok_or(short)?;
        let asked = self.connecting.take().ok_or(short)?;
        let svc = (first >> 16) as u16;
        let status = second & 0xff;
        let endpoint = (second >> 8) as u8;
        let max_size = second >> 16;
        if svc != asked {
            return Err(Error::Malformed("HTC connect response"));
        }
        if status != 0 {
            return Err(Error::Refused {
                what: "HTC service",
                code: status,
            });
        }
        let (up, down) = pipes_of(svc).ok_or(short)?;
        let slot = self
            .endpoints
            .get_mut(usize::from(endpoint))
            .filter(|e| endpoint != 0 && e.service == 0 && max_size > 0)
            .ok_or(Error::Malformed("HTC endpoint"))?;
        let flow = svc == service::WMI_CONTROL;
        *slot = Endpoint {
            service: svc,
            credit_flow: flow,
            credits: if flow { self.credit_total } else { 0 },
            sequence: 0,
            pipe: up,
        };
        Ok(Received::Connected(Connection { endpoint, up, down }))
    }

    fn credits(&mut self, mut trailer: &[u8]) -> Result<(), Error> {
        let bad = Error::Malformed("HTC trailer");
        while !trailer.is_empty() {
            let [id, len, _, _, rest @ ..] = trailer else {
                return Err(bad);
            };
            let (record, rest) = rest.split_at_checked(usize::from(*len)).ok_or(bad)?;
            if *id == RECORD_CREDITS {
                for report in record.chunks_exact(4) {
                    let [endpoint, credits, ..] = *report else {
                        continue;
                    };
                    if let Some(e) = self.endpoints.get_mut(usize::from(endpoint)) {
                        e.credits = e.credits.saturating_add(u32::from(credits));
                    }
                }
            }
            trailer = rest;
        }
        Ok(())
    }
}
