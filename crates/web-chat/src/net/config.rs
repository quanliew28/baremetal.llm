//! Which part the phone plays on the network, from the boot words.

use alloc::vec::Vec;

use smoltcp::wire::Ipv4Address;

/// Name servers kept.
pub const MAX_DNS: usize = 3;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Role {
    /// The phone has a fixed address and gives the computer one.
    #[default]
    Standalone,
    /// As [`Role::Standalone`], and the computer at the other end is asked for
    /// names and is the way out: a program there passes connections on.
    Helper,
    /// The phone asks a DHCP server for its address.
    Client,
    Static {
        address: Ipv4Address,
        prefix: u8,
        gateway: Option<Ipv4Address>,
        dns: Vec<Ipv4Address>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoleError {
    /// `net_role` is none of the four.
    UnknownRole,
    /// A word is there twice.
    Repeated,
    /// An address word without `net_role=static`.
    NotStatic,
    /// `static` without `net_ip`.
    MissingAddress,
    /// Not four numbers, or an address no host can have.
    BadAddress,
    /// Not `/1` to `/30`.
    BadPrefix,
    /// The address is its subnet's network or broadcast address.
    NetworkOrBroadcast,
    /// The gateway is no other host's address.
    BadGateway,
    GatewayOutsideSubnet,
    BadDns,
    TooManyDns,
}

/// Whether a single host may have it.
pub(crate) fn unicast(a: Ipv4Address) -> bool {
    let first = a.octets()[0];
    first != 0 && first != 127 && first < 224
}

fn mask(prefix: u8) -> u32 {
    u32::MAX
        .checked_shl(32 - u32::from(prefix.min(32)))
        .unwrap_or(0)
}

/// Whether `a` is in the subnet of `of`.
pub(crate) fn same_subnet(a: Ipv4Address, of: Ipv4Address, prefix: u8) -> bool {
    (a.to_bits() ^ of.to_bits()) & mask(prefix) == 0
}

/// Whether `a` is the network or the broadcast address of its subnet.
pub(crate) fn edge(a: Ipv4Address, prefix: u8) -> bool {
    let host = a.to_bits() & !mask(prefix);
    host == 0 || host == !mask(prefix)
}

/// Whether the phone can have this address.
pub(crate) fn check_address(a: Ipv4Address, prefix: u8) -> Result<(), RoleError> {
    if !(1..=30).contains(&prefix) {
        return Err(RoleError::BadPrefix);
    }
    if !unicast(a) {
        return Err(RoleError::BadAddress);
    }
    match edge(a, prefix) {
        true => Err(RoleError::NetworkOrBroadcast),
        false => Ok(()),
    }
}

/// Whether `gateway` can be the way out of the phone's subnet.
pub(crate) fn check_gateway(
    gateway: Ipv4Address,
    address: Ipv4Address,
    prefix: u8,
) -> Result<(), RoleError> {
    if !unicast(gateway) || gateway == address {
        return Err(RoleError::BadGateway);
    }
    if !same_subnet(gateway, address, prefix) {
        return Err(RoleError::GatewayOutsideSubnet);
    }
    match edge(gateway, prefix) {
        true => Err(RoleError::BadGateway),
        false => Ok(()),
    }
}

fn address(text: &str) -> Option<Ipv4Address> {
    text.parse().ok()
}

impl Role {
    /// What the boot words say; [`Role::Standalone`] if they say nothing.
    pub fn from_bootargs(bootargs: &str) -> Result<Role, RoleError> {
        let [mut role, mut ip, mut gw, mut dns] = [None; 4];
        for word in bootargs.split_ascii_whitespace() {
            let Some((name, value)) = word.split_once('=') else {
                continue;
            };
            let slot = match name {
                "bmllm.net_role" => &mut role,
                "bmllm.net_ip" => &mut ip,
                "bmllm.net_gw" => &mut gw,
                "bmllm.net_dns" => &mut dns,
                _ => continue,
            };
            if slot.replace(value).is_some() {
                return Err(RoleError::Repeated);
            }
        }
        let named = match role {
            None | Some("standalone") => Role::Standalone,
            Some("helper") => Role::Helper,
            Some("client") => Role::Client,
            Some("static") => return Role::fixed(ip, gw, dns),
            Some(_) => return Err(RoleError::UnknownRole),
        };
        match ip.or(gw).or(dns) {
            Some(_) => Err(RoleError::NotStatic),
            None => Ok(named),
        }
    }

    fn fixed(ip: Option<&str>, gw: Option<&str>, dns: Option<&str>) -> Result<Role, RoleError> {
        let ip = ip.ok_or(RoleError::MissingAddress)?;
        let (ip, prefix) = ip.split_once('/').ok_or(RoleError::BadPrefix)?;
        let digits = !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_digit());
        let prefix = prefix.parse().ok().filter(|_| digits);
        let gateway = match gw {
            Some(t) => Some(address(t).ok_or(RoleError::BadGateway)?),
            None => None,
        };
        let mut servers = Vec::new();
        for text in dns.into_iter().flat_map(|d| d.split(',')) {
            if servers.len() == MAX_DNS {
                return Err(RoleError::TooManyDns);
            }
            servers.push(address(text).ok_or(RoleError::BadDns)?);
        }
        let role = Role::Static {
            address: address(ip).ok_or(RoleError::BadAddress)?,
            prefix: prefix.ok_or(RoleError::BadPrefix)?,
            gateway,
            dns: servers,
        };
        role.check()?;
        Ok(role)
    }

    /// Whether the network is the phone's own, with one computer on it.
    pub fn own_network(&self) -> bool {
        matches!(self, Role::Standalone | Role::Helper)
    }

    /// Why the role cannot be used, if it cannot.
    pub fn check(&self) -> Result<(), RoleError> {
        let Role::Static {
            address,
            prefix,
            gateway,
            dns,
        } = self
        else {
            return Ok(());
        };
        check_address(*address, *prefix)?;
        if let Some(gateway) = gateway {
            check_gateway(*gateway, *address, *prefix)?;
        }
        if dns.len() > MAX_DNS {
            return Err(RoleError::TooManyDns);
        }
        match dns.iter().all(|&d| unicast(d)) {
            true => Ok(()),
            false => Err(RoleError::BadDns),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(words: &str) -> Result<Role, RoleError> {
        Role::from_bootargs(words)
    }

    #[test]
    fn the_words_name_the_roles() {
        assert_eq!(parse("quiet bmllm.net=1"), Ok(Role::Standalone));
        assert_eq!(parse("bmllm.net_role=standalone"), Ok(Role::Standalone));
        assert_eq!(parse("bmllm.net_role=helper"), Ok(Role::Helper));
        assert_eq!(parse("bmllm.net_role=client x=y"), Ok(Role::Client));
        let got = parse(
            "bmllm.net_role=static bmllm.net_ip=10.0.0.5/24 bmllm.net_gw=10.0.0.1 \
             bmllm.net_dns=10.0.0.1,1.1.1.1",
        );
        let ip = Ipv4Address::new;
        assert_eq!(
            got,
            Ok(Role::Static {
                address: ip(10, 0, 0, 5),
                prefix: 24,
                gateway: Some(ip(10, 0, 0, 1)),
                dns: alloc::vec![ip(10, 0, 0, 1), ip(1, 1, 1, 1)],
            })
        );
        let bare = parse("bmllm.net_role=static bmllm.net_ip=10.0.0.5/30");
        assert!(matches!(bare, Ok(Role::Static { gateway: None, .. })));
    }

    #[test]
    fn a_wrong_word_is_refused_with_the_reason() {
        use RoleError::*;
        let fixed = |rest: &str| parse(&alloc::format!("bmllm.net_role=static {rest}"));
        let ip = "bmllm.net_ip=10.0.0.5/24";
        for (words, why) in [
            ("", MissingAddress),
            ("bmllm.net_ip=10.0.0.5", BadPrefix),
            ("bmllm.net_ip=10.0.0.5/0", BadPrefix),
            ("bmllm.net_ip=10.0.0.5/31", BadPrefix),
            ("bmllm.net_ip=10.0.0.5/+24", BadPrefix),
            ("bmllm.net_ip=10.0.0.5/999", BadPrefix),
            ("bmllm.net_ip=10.0.0/24", BadAddress),
            ("bmllm.net_ip=224.0.0.1/24", BadAddress),
            ("bmllm.net_ip=127.0.0.1/8", BadAddress),
            ("bmllm.net_ip=10.0.0.0/24", NetworkOrBroadcast),
            ("bmllm.net_ip=10.0.0.255/24", NetworkOrBroadcast),
        ] {
            assert_eq!(fixed(words), Err(why), "{words}");
        }
        for (words, why) in [
            ("bmllm.net_gw=10.0.1.1", GatewayOutsideSubnet),
            ("bmllm.net_gw=10.0.0.5", BadGateway),
            ("bmllm.net_gw=10.0.0.255", BadGateway),
            ("bmllm.net_gw=x", BadGateway),
            ("bmllm.net_dns=0.0.0.0", BadDns),
            ("bmllm.net_dns=1.1.1.1,", BadDns),
            ("bmllm.net_dns=1.1.1.1,1.0.0.1,8.8.8.8,9.9.9.9", TooManyDns),
            ("bmllm.net_ip=10.0.0.6/24", Repeated),
        ] {
            assert_eq!(fixed(&alloc::format!("{ip} {words}")), Err(why), "{words}");
        }
        assert_eq!(parse("bmllm.net_role=router"), Err(UnknownRole));
        assert_eq!(parse("bmllm.net_gw=10.0.0.1"), Err(NotStatic));
        assert_eq!(
            parse("bmllm.net_role=client bmllm.net_ip=1.2.3.4/8"),
            Err(NotStatic)
        );
    }
}
