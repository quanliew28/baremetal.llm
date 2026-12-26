//! Starting the DSP step by step, speaking to it, and stopping it again.

use alloc::vec::Vec;
use core::fmt;

use crate::apr::{self, SVC_CORE};
use crate::glink::{self, Glink};
use crate::mdt::{self, Plan};
use crate::session::Transport;
use crate::shared::{Shared, SMEM_SIZE};
use crate::{q6, qmp, scm, smem, smp2p};

/// The memory the device tree reserves for the DSP (`pil_adsp_region`).
pub const MEMORY_BASE: u64 = 0x8bb0_0000;
pub const MEMORY_SIZE: u32 = 0x250_0000;

/// Where the shared memory is (`qcom,smem`).
pub const SMEM_BASE: u64 = 0x8090_0000;
/// The last step.
pub const STEPS: u8 = 8;
/// How long the DSP has to say it is up.
const BOOT_MS: u64 = 10_000;
const LINK_MS: u64 = 5_000;
const SERVICES_MS: u64 = 10_000;
const STOP_MS: u64 = 2_000;

/// What the steps touch. Every method is bounded.
pub trait Hw: Shared {
    fn now_ms(&mut self) -> u64;
    fn pause_us(&mut self, us: u32);
    /// A line of the log: what is about to be touched, and what was found.
    fn log(&mut self, line: fmt::Arguments<'_>);
    /// Whether the boot device tree reserves this memory, so that our
    /// allocator never had it.
    fn reserved(&mut self, base: u64, size: u64) -> bool;
    /// Whether this memory is mapped without caches. The DSP does not see
    /// ours, so a cached line written back could undo what it wrote.
    fn uncached(&mut self, base: u64, size: u64) -> bool;
    /// Takes or gives back the shared memory's hardware lock.
    fn lock(&mut self, take: bool) -> bool;
    /// The DSP's doorbell for `signal` (0 GLINK, 2 SMP2P).
    fn ring(&mut self, signal: u16);
    fn ring_aop(&mut self);
    /// Listens for the DSP's doorbells, or stops and clears them.
    fn listen(&mut self, on: bool);
    /// Asks for the DSP's two rails at the device tree's level, or gives our
    /// request back.
    fn rails(&mut self, on: bool) -> Result<(), &'static str>;
    fn aoss_read(&mut self, at: u32) -> u32;
    fn aoss_write(&mut self, at: u32, value: u32);
    /// One secure-world call: its status (0 is success) and its result.
    fn scm(&mut self, call: &scm::PasCall) -> (i32, u64);
    /// A copy of the image's header file for the secure world; its physical
    /// address.
    fn metadata(&mut self, mdt: &[u8]) -> Option<u64>;
    /// Puts `data` and then `zeros` zero bytes at `offset` of the DSP's
    /// memory, cleans the caches and reads it back.
    fn place(&mut self, offset: u32, data: &[u8], zeros: u32) -> bool;
}

/// The image's files, as the kernel read them.
#[derive(Clone, Copy, Debug)]
pub struct Image<'a> {
    pub mdt: &'a [u8],
    /// The number of each `adsp.bNN` and its bytes.
    pub segments: &'a [(usize, &'a [u8])],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stopped {
    pub step: u8,
    pub why: &'static str,
}

/// The DSP and what we have changed for it.
#[derive(Debug)]
pub struct Dsp<H> {
    hw: H,
    plan: Option<Plan>,
    ours: u32,
    descriptor: u32,
    theirs: Option<u32>,
    glink: Option<Glink>,
    listening: bool,
    rails: bool,
    loaded: bool,
    started: bool,
    apr: alloc::collections::VecDeque<Vec<u8>>,
    token: u32,
    step: u8,
}

impl<H: Hw> Dsp<H> {
    pub fn new(hw: H) -> Self {
        Dsp {
            hw,
            plan: None,
            ours: 0,
            descriptor: 0,
            theirs: None,
            glink: None,
            listening: false,
            rails: false,
            loaded: false,
            started: false,
            apr: Default::default(),
            token: 0,
            step: 0,
        }
    }

    pub fn hw(&mut self) -> &mut H {
        &mut self.hw
    }

    /// Out of reset and not yet shut down.
    pub fn started(&self) -> bool {
        self.started
    }

    /// Where the two SMP2P items are, for the panic path.
    pub fn smp2p_items(&self) -> Option<(u32, u32)> {
        Some((self.ours, self.theirs?))
    }

    /// Steps 1 to `last`. A step that does not find what it needs ends it,
    /// and what was changed is undone.
    pub fn start(&mut self, image: Image<'_>, last: u8) -> Result<(), Stopped> {
        for step in 1..=last.min(STEPS) {
            self.step = step;
            let result = match step {
                1 => self.look(),
                2 => self.check(image),
                3 => self.give(image),
                4 => self.load(image),
                5 => self.items(),
                6 => self.boot(),
                7 => self.link(),
                _ => self.services(),
            };
            if let Err(why) = result {
                self.say(format_args!("FAILED: {why}"));
                self.stop();
                return Err(Stopped { step, why });
            }
            self.say(format_args!("done"));
        }
        Ok(())
    }

    fn say(&mut self, line: fmt::Arguments<'_>) {
        let step = self.step;
        self.hw.log(format_args!("adsp: {step}: {line}"));
    }

    fn look(&mut self) -> Result<(), &'static str> {
        self.say(format_args!(
            "about to read the device tree and the shared memory at 0x80900000; nothing is written"
        ));
        if !self.hw.reserved(MEMORY_BASE, MEMORY_SIZE.into()) {
            return Err("the DSP's memory is not reserved by the boot device tree");
        }
        let p = smem::partition(&mut self.hw, smem::APPS, smem::ADSP)
            .ok_or("no shared memory partition for the DSP")?;
        self.say(format_args!(
            "partition of {:#x} bytes at +{:#x}",
            p.size, p.at
        ));
        if smem::find(&mut self.hw, smp2p::ITEM_THEIRS).is_some() {
            return Err("the DSP has run since the phone was started");
        }
        Ok(())
    }

    fn check(&mut self, image: Image<'_>) -> Result<(), &'static str> {
        self.say(format_args!(
            "about to check the image's headers; no hardware"
        ));
        let plan = mdt::plan(image.mdt, MEMORY_BASE as u32, MEMORY_SIZE)
            .map_err(|_| "the image's header is not understood or does not fit")?;
        for s in &plan.segments {
            let data = segment(image, s.index);
            if s.file_size != 0 && data.map(<[u8]>::len) != Some(s.file_size as usize) {
                return Err("a segment file is missing or of another length");
            }
        }
        self.say(format_args!(
            "{} segments, {:#x} bytes, relocatable {}",
            plan.segments.len(),
            plan.size,
            plan.relocatable
        ));
        self.plan = Some(plan);
        Ok(())
    }

    fn give(&mut self, image: Image<'_>) -> Result<(), &'static str> {
        let plan = self.plan.as_ref().ok_or("no checked image")?;
        let (size, relocatable) = (plan.size, plan.relocatable);
        if !self.hw.uncached(SMEM_BASE, SMEM_SIZE.into())
            || !self.hw.uncached(MEMORY_BASE, MEMORY_SIZE.into())
        {
            return Err("the kernel maps the shared or the DSP's memory cached");
        }
        self.say(format_args!(
            "about to hand the image's header to the secure world (PAS 1) and name its memory"
        ));
        let at = self
            .hw
            .metadata(image.mdt)
            .ok_or("no memory for the header")?;
        self.secure(&scm::init_image(at))?;
        if relocatable {
            self.secure(&scm::mem_setup(MEMORY_BASE, size.into()))?;
        }
        self.loaded = true;
        Ok(())
    }

    fn secure(&mut self, call: &scm::PasCall) -> Result<(), &'static str> {
        let (status, result) = self.hw.scm(call);
        if status != 0 || result != 0 {
            self.say(format_args!(
                "secure world call {:#x}: status {status}, result {result:#x}",
                call.function_id
            ));
            return Err("the secure world refused");
        }
        Ok(())
    }

    fn load(&mut self, image: Image<'_>) -> Result<(), &'static str> {
        let plan = self.plan.clone().ok_or("no checked image")?;
        if !self.loaded {
            return Err("the secure world has not taken the header");
        }
        self.say(format_args!(
            "about to write {:#x} bytes at {MEMORY_BASE:#x} and read them back",
            plan.size
        ));
        for s in &plan.segments {
            let data = if s.file_size == 0 {
                &[]
            } else {
                segment(image, s.index).ok_or("a segment file is missing")?
            };
            if !self.hw.place(s.offset, data, s.memory_size - s.file_size) {
                return Err("the DSP's memory does not read back as written");
            }
        }
        Ok(())
    }

    fn items(&mut self) -> Result<(), &'static str> {
        self.say(format_args!(
            "about to take the shared memory's lock (0x01f43000) and make items 429, 478, 479"
        ));
        if !self.hw.lock(true) {
            return Err("the shared memory's lock stays held");
        }
        let made = self.make_items();
        self.hw.lock(false);
        let (ours, descriptor) = made?;
        self.say(format_args!(
            "about to fill our SMP2P item and zero our GLINK marks"
        ));
        smp2p::init_ours(&mut self.hw, ours);
        Glink::reset_marks(&mut self.hw, descriptor);
        (self.ours, self.descriptor) = (ours, descriptor);
        Ok(())
    }

    fn make_items(&mut self) -> Result<(u32, u32), &'static str> {
        let mut at = [0; 3];
        let wanted = [
            (smp2p::ITEM_OURS, smp2p::SIZE),
            (glink::ITEM_DESCRIPTOR, 32),
            (glink::ITEM_OUR_QUEUE, glink::QUEUE_BYTES),
        ];
        for (at, (id, bytes)) in at.iter_mut().zip(wanted) {
            let item = match smem::find(&mut self.hw, id) {
                Some(i) if i.size == bytes => i,
                Some(_) => return Err("an item is there with another size"),
                None => {
                    smem::alloc(&mut self.hw, id, bytes).map_err(|_| "an item cannot be made")?
                }
            };
            if item.at % 4 != 0 {
                return Err("an item is not aligned");
            }
            *at = item.at;
        }
        Ok((at[0], at[1]))
    }

    fn boot(&mut self) -> Result<(), &'static str> {
        if !self.loaded || self.ours == 0 {
            return Err("the image or the items are not in place");
        }
        self.say(format_args!(
            "about to listen on IPCC (0x408000), ask RPMh for lcx and lmx, tell AOSS (0x0c300000), \
             and ask the secure world to authenticate and start the DSP"
        ));
        self.hw.listen(true);
        self.listening = true;
        self.hw.rails(true)?;
        self.rails = true;
        qmp::load_state(&mut self.hw, true)?;
        let started = self.secure(&scm::auth_and_reset());
        if started.is_err() {
            let _ = qmp::load_state(&mut self.hw, false);
        }
        started?;
        self.started = true;
        self.hw.ring(2);
        let end = self.hw.now_ms() + BOOT_MS;
        for _ in 0..BOOT_MS * 5 {
            if self.theirs.is_none() {
                self.theirs = smem::find(&mut self.hw, smp2p::ITEM_THEIRS)
                    .filter(|i| i.size >= smp2p::SIZE && i.at % 4 == 0)
                    .map(|i| i.at);
            }
            if let Some(theirs) = self.theirs {
                if smp2p::listen(&mut self.hw, self.ours, theirs) {
                    self.hw.ring(2);
                }
                let state = smp2p::their_state(&mut self.hw, theirs);
                if state & smp2p::FATAL != 0 {
                    return Err("the DSP gave up");
                }
                if state & smp2p::HANDOVER != 0 {
                    self.release_rails();
                }
                if state & smp2p::READY != 0 {
                    self.say(format_args!("the DSP is up, its word is {state:#x}"));
                    return Ok(());
                }
            }
            if self.hw.now_ms() > end {
                break;
            }
            self.hw.pause_us(200);
        }
        Err("the DSP did not say it is up")
    }

    fn release_rails(&mut self) {
        if self.rails {
            if let Err(why) = self.hw.rails(false) {
                self.say(format_args!("the rails are not given back: {why}"));
            }
            self.rails = false;
        }
    }

    fn link(&mut self) -> Result<(), &'static str> {
        self.say(format_args!(
            "about to speak GLINK through the shared memory's queues"
        ));
        let mut glink = Glink::find(&mut self.hw).map_err(|_| "GLINK's items are not there")?;
        glink.start(&mut self.hw);
        self.glink = Some(glink);
        let end = self.hw.now_ms() + LINK_MS;
        for _ in 0..LINK_MS * 2 {
            self.pump();
            if self.glink.as_ref().is_some_and(|g| g.is_open(glink::APR)) {
                return Ok(());
            }
            if self.hw.now_ms() > end || !self.alive() {
                break;
            }
            self.hw.pause_us(1000);
        }
        Err("the DSP did not open its audio channel")
    }

    /// Asks the core service until the audio services are up, then which
    /// there are.
    fn services(&mut self) -> Result<(), &'static str> {
        self.say(format_args!(
            "about to ask the audio services whether they are up"
        ));
        let end = self.hw.now_ms() + SERVICES_MS;
        loop {
            let state = self.ask(q6::CORE_GET_STATE, q6::CORE_GET_STATE_RSP);
            if state.as_ref().is_some_and(|r| r.first() == Some(&1)) {
                break;
            }
            if self.hw.now_ms() > end || !self.alive() {
                return Err("the audio services do not say they are up");
            }
            self.hw.pause_us(200_000);
        }
        if let Some(words) = self.ask(q6::CORE_GET_VERSIONS, q6::CORE_GET_VERSIONS_RSP) {
            self.say(format_args!("services and versions: {words:x?}"));
        }
        Ok(())
    }

    /// One question to the core service, its answer's words (at most 64).
    fn ask(&mut self, opcode: u32, wanted: u32) -> Option<Vec<u32>> {
        self.token += 1;
        let token = self.token;
        let packet = apr::encode(SVC_CORE, 0, token, opcode, &[])?;
        let end = self.hw.now_ms() + 500;
        let mut sent = false;
        for _ in 0..1000 {
            sent = sent || self.send(&packet);
            while let Some(data) = self.receive() {
                let Some(p) = apr::decode(&data) else {
                    continue;
                };
                if p.token == token && p.opcode == wanted {
                    return Some((0..64).map_while(|i| p.word(i)).collect());
                }
            }
            if self.hw.now_ms() > end {
                break;
            }
            self.hw.pause_us(1000);
        }
        None
    }

    /// Takes what the DSP has sent: SMP2P's words, GLINK's messages.
    fn pump(&mut self) {
        if let Some(theirs) = self.theirs {
            if smp2p::listen(&mut self.hw, self.ours, theirs) {
                self.hw.ring(2);
            }
        }
        let Some(glink) = &mut self.glink else { return };
        glink.pump(&mut self.hw);
        while let Some(m) = glink.receive() {
            if m.channel == glink::APR {
                if self.apr.len() < glink::MAX_WAITING {
                    self.apr.push_back(m.data);
                }
            } else if let Some(hello) = glink::qrtr_answer(&m.data) {
                glink.send(&mut self.hw, glink::QRTR, &hello);
            }
        }
        if glink.take_ring() {
            self.hw.ring(0);
        }
    }

    /// Asked to stop, shut down by the secure world, and everything we asked
    /// for given back. True when nothing is left running.
    pub fn stop(&mut self) -> bool {
        self.glink = None;
        self.apr.clear();
        if self.started {
            self.say(format_args!(
                "about to ask the DSP to stop, then the secure world to shut it down"
            ));
            if let Some(theirs) = self.theirs {
                ask_to_stop(&mut self.hw, self.ours, theirs, STOP_MS);
            }
            let (status, result) = self.hw.scm(&scm::shutdown());
            if status != 0 || result != 0 {
                self.say(format_args!(
                    "THE SECURE WORLD DOES NOT SHUT THE DSP DOWN: {status}, {result:#x}"
                ));
                return false;
            }
            self.started = false;
            self.loaded = false;
            if let Err(why) = qmp::load_state(&mut self.hw, false) {
                self.say(format_args!("{why}"));
            }
            self.say(format_args!("the DSP is shut down"));
        }
        self.release_rails();
        if core::mem::take(&mut self.listening) {
            self.hw.listen(false);
        }
        true
    }
}

/// Our "stop" bit, the DSP's acknowledgement waited for, the bit taken back.
/// Also for the panic path: no allocation, no lock.
pub fn ask_to_stop<H: Hw>(hw: &mut H, ours: u32, theirs: u32, ms: u64) -> bool {
    let state = smp2p::their_state(hw, theirs);
    if state & smp2p::STOP_ACK != 0 {
        return true;
    }
    if state & smp2p::READY == 0 || state & smp2p::FATAL != 0 || !smp2p::set_stop(hw, ours, true) {
        return false;
    }
    hw.ring(2);
    let end = hw.now_ms() + ms;
    let mut state = 0;
    for _ in 0..ms * 5 {
        state = smp2p::their_state(hw, theirs);
        if state & (smp2p::STOP_ACK | smp2p::FATAL) != 0 || hw.now_ms() > end {
            break;
        }
        hw.pause_us(200);
    }
    smp2p::set_stop(hw, ours, false);
    hw.ring(2);
    state & smp2p::STOP_ACK != 0
}

fn segment<'a>(image: Image<'a>, index: usize) -> Option<&'a [u8]> {
    image.segments.iter().find(|s| s.0 == index).map(|s| s.1)
}

impl<H: Hw> Transport for Dsp<H> {
    fn send(&mut self, packet: &[u8]) -> bool {
        let Some(glink) = &mut self.glink else {
            return false;
        };
        let sent = glink.send(&mut self.hw, glink::APR, packet);
        if glink.take_ring() {
            self.hw.ring(0);
        }
        sent
    }

    fn receive(&mut self) -> Option<Vec<u8>> {
        if self.apr.is_empty() {
            self.pump();
        }
        self.apr.pop_front()
    }

    fn alive(&mut self) -> bool {
        let fatal = self
            .theirs
            .is_some_and(|t| smp2p::their_state(&mut self.hw, t) & smp2p::FATAL != 0);
        self.started && !fatal && self.glink.as_ref().is_some_and(|g| !g.broken())
    }
}
