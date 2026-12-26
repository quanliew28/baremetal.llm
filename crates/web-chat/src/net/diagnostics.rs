//! The network in numbers, for the console and `GET /api/network`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use smoltcp::wire::Ipv4Address;

use super::{Fault, Link, Net, Role, State};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostics {
    pub role: &'static str,
    pub state: State,
    /// With the length of its prefix.
    pub address: Option<(Ipv4Address, u8)>,
    pub gateway: Option<Ipv4Address>,
    pub name_servers: Vec<Ipv4Address>,
    /// The DHCP lease and what is left of it, in seconds.
    pub lease: Option<(u32, u32)>,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub fault: Option<Fault>,
    pub internet_ready: bool,
    /// What connections out use now: `cable` or `wifi`. The rest but
    /// `internet_ready` is the cable's.
    pub interface: &'static str,
    /// The Wi-Fi interface, if there is one: its state and address.
    pub wifi: Option<(State, Option<Ipv4Address>)>,
}

impl<L: Link> Net<L> {
    pub fn diagnostics(&self) -> Diagnostics {
        let (bytes_in, bytes_out) = self.traffic();
        Diagnostics {
            role: match self.role {
                Role::Standalone => "standalone",
                Role::Helper => "helper",
                Role::Client => "client",
                Role::Static { .. } => "static",
            },
            state: self.status(),
            address: self.addresses.as_ref().map(|a| (a.address, a.prefix)),
            gateway: self.gateway(),
            name_servers: self.name_servers().to_vec(),
            lease: self.lease(),
            bytes_in,
            bytes_out,
            fault: self.fault(),
            internet_ready: self.internet_ready(),
            interface: self.outbound_interface(),
            wifi: self.wifi().map(|w| (w.status(), w.address())),
        }
    }
}

/// A word or an address of ours as a JSON value: neither needs escaping.
fn quoted(value: Option<String>) -> String {
    value.map_or("null".into(), |v| format!("\"{v}\""))
}

impl Diagnostics {
    pub fn json(&self) -> String {
        let servers: Vec<String> = self
            .name_servers
            .iter()
            .map(|s| format!("\"{s}\""))
            .collect();
        let number = |n: Option<u32>| n.map_or("null".into(), |n| format!("{n}"));
        format!(
            "{{\"role\":\"{}\",\"state\":\"{}\",\"address\":{},\"gateway\":{},\
             \"dns\":[{}],\"lease\":{},\"lease_left\":{},\"bytes_in\":{},\"bytes_out\":{},\
             \"error\":{},\"internet_ready\":{},\"interface\":\"{}\",\
             \"wifi_state\":{},\"wifi_address\":{}}}",
            self.role,
            self.state.word(),
            quoted(self.address.map(|(a, p)| format!("{a}/{p}"))),
            quoted(self.gateway.map(|g| format!("{g}"))),
            servers.join(","),
            number(self.lease.map(|l| l.0)),
            number(self.lease.map(|l| l.1)),
            self.bytes_in,
            self.bytes_out,
            quoted(self.fault.map(|f| f.word().into())),
            self.internet_ready,
            self.interface,
            quoted(self.wifi.map(|w| w.0.word().into())),
            quoted(self.wifi.and_then(|w| w.1).map(|a| format!("{a}"))),
        )
    }
}
