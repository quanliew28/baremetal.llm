//! How far the network has come, and what was last wrong with it.

/// How long a DHCP server is waited for before the state says so. The client
/// keeps asking.
pub const DHCP_WAIT_MS: u64 = 30_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Turned off.
    Disabled,
    LinkDown,
    /// Asking a DHCP server.
    Configuring,
    /// An address, and nothing beyond its subnet.
    LocalReady,
    /// An address, a gateway and a name server.
    Routed,
    /// An address, and only part of a way out: a gateway without a name server,
    /// the other way round, or a gateway that was refused.
    Degraded,
    /// No address, and a reason: see [`Fault`].
    Failed,
}

/// What was last wrong.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// No DHCP answer in [`DHCP_WAIT_MS`].
    NoDhcpServer,
    /// The lease ran out, or the server took it back.
    LeaseLost,
    /// The server or the settings named an address the phone cannot have.
    BadAddress,
    /// The server named a gateway that is not in the subnet.
    BadGateway,
    LinkLost,
    /// The lease's subnet holds the cable's addresses: it is not used.
    CableSubnet,
}

impl State {
    pub fn word(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::LinkDown => "link_down",
            Self::Configuring => "configuring",
            Self::LocalReady => "local_ready",
            Self::Routed => "routed",
            Self::Degraded => "degraded",
            Self::Failed => "failed",
        }
    }
}

impl Fault {
    pub fn word(self) -> &'static str {
        match self {
            Self::NoDhcpServer => "no_dhcp_server",
            Self::LeaseLost => "lease_lost",
            Self::BadAddress => "bad_address",
            Self::BadGateway => "bad_gateway",
            Self::LinkLost => "link_lost",
            Self::CableSubnet => "cable_subnet",
        }
    }

    /// What the screen says where the address would be.
    pub fn sentence(self) -> &'static str {
        match self {
            Self::NoDhcpServer => "No address: the network gives none.",
            Self::LeaseLost => "No address: the network took it back.",
            Self::BadAddress => "No address: the network offered one that cannot be used.",
            Self::BadGateway => "The network named a router that cannot be used.",
            Self::LinkLost => "No address: the link was lost.",
            Self::CableSubnet => "Not used: the network has the same addresses as the cable.",
        }
    }
}
