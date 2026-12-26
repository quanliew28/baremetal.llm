//! Which redirects are followed, and with what.

use crate::head::Head;
use crate::request::{Body, Method, Request};
use crate::{Error, Host, RedirectFault, Scheme, Url};
use alloc::string::String;
use alloc::vec::Vec;
use core::net::Ipv4Addr;

pub const MAX_REDIRECTS: u8 = 5;

/// One per request that the caller made; it remembers where it has been.
#[derive(Clone)]
pub struct Redirects {
    max: u8,
    replay: bool,
    seen: Vec<String>,
}

impl core::fmt::Debug for Redirects {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Redirects({} of {})", self.seen.len(), self.max)
    }
}

impl Default for Redirects {
    fn default() -> Self {
        Self::new(MAX_REDIRECTS)
    }
}

/// A private, link-local or loopback address, written as one.
fn at_home(url: &Url) -> bool {
    let Host::V4(octets) = url.host else {
        return false;
    };
    let ip = Ipv4Addr::from(octets);
    ip.is_private() || ip.is_link_local() || ip.is_loopback()
}

/// Whether `status` asks to go elsewhere.
pub fn is_redirect(status: u16) -> bool {
    matches!(status, 301 | 302 | 303 | 307 | 308)
}

impl Redirects {
    pub fn new(max: u8) -> Self {
        Self {
            max,
            replay: false,
            seen: Vec::new(),
        }
    }

    /// Lets a POST or PUT be sent again with its body.
    pub fn replay_posts(&mut self) {
        self.replay = true;
    }

    /// The request to send after `head` answered `request`.
    pub fn follow(&mut self, request: &Request, head: &Head) -> Result<Request, Error> {
        let fault = |f| Error::Redirect(f);
        if !is_redirect(head.status) {
            return Err(Error::Status(head.status));
        }
        let location = head
            .header("location")
            .ok_or(fault(RedirectFault::BadTarget))?;
        let url = request
            .url
            .resolve(location)
            .map_err(|_| fault(RedirectFault::BadTarget))?;
        // Without TLS nobody vouches for the bytes: only at home, and never
        // after an address that had it.
        if url.scheme == Scheme::Http && (request.url.scheme == Scheme::Https || !at_home(&url)) {
            return Err(fault(RedirectFault::Downgrade));
        }
        if self.seen.len() >= usize::from(self.max) {
            return Err(fault(RedirectFault::TooMany));
        }
        let mut next = request.clone();
        let changes = matches!(next.method, Method::Post | Method::Put);
        if head.status == 303 && next.method != Method::Head {
            next.method = Method::Get;
            next.body = Body::Empty;
            next.headers
                .retain(|h| !h.name.eq_ignore_ascii_case("content-type"));
        } else if changes && !self.replay {
            return Err(fault(RedirectFault::Replay));
        }
        if !request.url.same_origin(&url) {
            next.headers.retain(|h| !h.secret);
        }
        let from = request.url.text();
        let to = url.text();
        let again = next.method == request.method && from == to;
        if again || self.seen.contains(&to) {
            return Err(fault(RedirectFault::Loop));
        }
        self.seen.try_reserve(1).map_err(|_| Error::Memory)?;
        self.seen.push(from);
        next.url = url;
        Ok(next)
    }
}

#[cfg(test)]
mod tests;
