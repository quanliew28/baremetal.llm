//! A DHCP server with one address to give.

use alloc::vec;
use alloc::vec::Vec;

use smoltcp::wire::{DhcpMessageType, DhcpPacket, DhcpRepr, Ipv4Address};

use super::{HOST_IP, PHONE_IP};

const LEASE_S: u32 = 3600;

/// The answer to `packet`, if it is a client's request for this server.
pub fn answer(packet: &[u8]) -> Option<Vec<u8>> {
    let packet = DhcpPacket::new_checked(packet).ok()?;
    let ask = DhcpRepr::parse(&packet).ok()?;
    let wanted = ask.requested_ip.unwrap_or(ask.client_ip);
    let kind = match ask.message_type {
        DhcpMessageType::Discover => DhcpMessageType::Offer,
        // Another server's offer was taken.
        DhcpMessageType::Request if ask.server_identifier.is_some_and(|s| s != PHONE_IP) => {
            return None
        }
        DhcpMessageType::Request if wanted == HOST_IP => DhcpMessageType::Ack,
        // An address from another network: ask again.
        DhcpMessageType::Request => DhcpMessageType::Nak,
        _ => return None,
    };
    let given = kind != DhcpMessageType::Nak;
    let reply = DhcpRepr {
        message_type: kind,
        transaction_id: ask.transaction_id,
        secs: 0,
        client_hardware_address: ask.client_hardware_address,
        client_ip: Ipv4Address::UNSPECIFIED,
        your_ip: if given {
            HOST_IP
        } else {
            Ipv4Address::UNSPECIFIED
        },
        server_ip: PHONE_IP,
        router: None,
        subnet_mask: given.then_some(Ipv4Address::new(255, 255, 255, 0)),
        relay_agent_ip: Ipv4Address::UNSPECIFIED,
        broadcast: true,
        requested_ip: None,
        client_identifier: None,
        server_identifier: Some(PHONE_IP),
        parameter_request_list: None,
        dns_servers: None,
        max_size: None,
        lease_duration: given.then_some(LEASE_S),
        renew_duration: None,
        rebind_duration: None,
        additional_options: &[],
    };
    let mut out = vec![0; reply.buffer_len()];
    reply
        .emit(&mut DhcpPacket::new_unchecked(&mut out[..]))
        .ok()?;
    Some(out)
}
