#![no_std]
#![forbid(unsafe_code)]

//! Host-testable USB CDC-ACM protocol core for bare-metal alioth.
//!
//! This crate contains no MMIO, no DMA and no `unsafe`: it is the pure protocol
//! and binary-format half of the DWC3 USB device-mode driver:
//!
//! * [`descriptors`]: device/config/IAD/CDC-ACM/string descriptor builder for
//!   a high-speed CDC-ACM serial port (test VID/PID `0x1209:0x0001`).
//! * [`setup`]: USB setup-packet parsing and request classification.
//! * [`control`]: the EP0 control-transfer state machine, standard and
//!   CDC-ACM class requests, line-coding state and stall handling.
//! * [`ether`]: Ethernet frames of the optional CDC-ECM network function.
//! * [`event`]: decoding of DWC3 event-buffer entries (device + endpoint
//!   events).
//! * [`gate`]: when a console write may wait for the host.
//! * [`link`]: printed text with positions, to resume after a disconnect.
//! * [`ring`]: fixed-capacity TX/RX byte ring (overflow policies).
//! * [`trb`]: DWC3 transfer request block encode/decode.
//!
//! Nothing here has been validated on physical hardware; see
//! `docs/hardware/usb-dwc3.md` for the DWC3 register-level driver in
//! `platform/alioth/src/usb/`.

pub mod control;
pub mod descriptors;
pub mod ether;
pub mod event;
pub mod gate;
pub mod link;
pub mod ring;
pub mod setup;
pub mod trb;

pub use control::{ControlLineState, ControlPipe, LineCoding, Next, SetupOutcome, MAX_REPLY};
pub use descriptors::{Descriptors, Speed, TEST_PID, TEST_VID};
pub use event::{
    DeviceEvent, DeviceEventKind, EndpointEvent, EndpointEventKind, Event, EP_STATUS_BUS_ERROR,
    EP_STATUS_CONTROL_DATA, EP_STATUS_CONTROL_STATUS,
};
pub use ring::{ByteRing, Inbox};
pub use setup::{Recipient, RequestType, SetupPacket};
pub use trb::{Trb, TrbType, TRB_STATUS_SETUP_PENDING};
pub mod msc;
