//! The phone's side of `drivers/camera`: registers, RPMh votes, the frames'
//! memory, the tables from the model disk and the mark on the screen.
//! Nothing here runs without `bmllm.cam`.

extern crate alloc;

use alloc::alloc::{alloc_zeroed, Layout as Block_};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, Ordering};

use ::camera::hw::{Block, Hw, Reg};
use ::camera::mem::{Memory, BUFFER_BYTES, PAGE};
use ::camera::table::{Table, MAX_TABLE_BYTES};
use ::camera::{capture, identify, look, test_pattern, Once, Say, Stream};
use image_prep::Rgb;
use sm8250::rpmh;
use storage_api::FileStore;

pub use ::camera::{Error, Options, Request, Sensor, Step};

use crate::board::{CONT_SPLASH_BASE, FB_HEIGHT, FB_STRIDE_BYTES, FB_WIDTH};

/// The most pixels of a picture handed out.
const MAX_PICTURE: usize = 1080 * 1440;
/// How long step 4 leaves its picture on the screen.
const SHOW_US: u32 = 5_000_000;
/// Step 5: pictures asked for, and the pause between them.
const DEMANDS: u32 = 10;
const DEMAND_GAP_US: u32 = 200_000;
/// The mark: a red square in the top right corner.
const MARK: u32 = 48;
const MARK_X: u32 = FB_WIDTH - MARK - 8;
const MARK_Y: u32 = 8;
/// ARC level of NOM.
const NOM: u16 = 256;
const RPMH_POLLS: u32 = 1_000_000;

/// The frames' memory. Taken once and never given back: a device that was not
/// stopped could still write to it.
static FRAMES: Once = Once::new();

fn base(block: Block) -> usize {
    match block {
        Block::Gcc => 0x0010_0000,
        Block::Camcc => 0x0ad0_0000,
        Block::TlmmSouth => 0x0f50_0000,
        Block::TlmmNorth => 0x0f90_0000,
        Block::Smmu => 0x1500_0000,
        Block::Csid => 0x0acd_9200,
        Block::Ife => 0x0acd_9000,
        Block::Csiphy(n) => 0x0ac6_a000 + 0x2000 * usize::from(n),
    }
}

struct Phone {
    /// The pixels under the mark while it is up.
    under: Option<Vec<u32>>,
    drawn_at: u64,
}

impl Phone {
    fn new() -> Self {
        Phone {
            under: None,
            drawn_at: 0,
        }
    }
}

fn now_us() -> u64 {
    // The 19.2 MHz counter.
    (u128::from(crate::timer::counter_value()) * 5 / 96) as u64
}

/// One pixel of the screen; the callers keep `x` and `y` inside it.
fn pixel(x: u32, y: u32) -> *mut u32 {
    let at = y as usize * FB_STRIDE_BYTES as usize + x as usize * 4;
    (CONT_SPLASH_BASE as usize + at) as *mut u32
}

fn save(x: u32, y: u32, w: u32, h: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity((w * h) as usize);
    for row in y..(y + h).min(FB_HEIGHT) {
        for col in x..(x + w).min(FB_WIDTH) {
            // SAFETY: inside the framebuffer, which the board maps Normal-NC.
            out.push(unsafe { pixel(col, row).read_volatile() });
        }
    }
    out
}

fn paint(x: u32, y: u32, w: u32, h: u32, mut colour: impl FnMut(u32, u32) -> u32) {
    for row in y..(y + h).min(FB_HEIGHT) {
        for col in x..(x + w).min(FB_WIDTH) {
            // SAFETY: inside the framebuffer, which the board maps Normal-NC.
            unsafe { pixel(col, row).write_volatile(colour(col - x, row - y)) };
        }
    }
}

fn rgb_word(r: u8, g: u8, b: u8) -> u32 {
    let (hi, lo) = match crate::board::framebuffer_format() {
        platform_api::PixelFormat::Xbgr8888 => (b, r),
        _ => (r, b),
    };
    u32::from(hi) << 16 | u32::from(g) << 8 | u32::from(lo)
}

/// Sends one active-only request on the applications processor's RSC.
fn rpmh_send(cmds: &[(u32, u32)]) -> Result<(), rpmh::RpmhError> {
    // SAFETY: the apps RSC's DRV-2 window is device memory in the low mapping;
    // the version register is read-only.
    let id = unsafe { crate::mmio::read32(rpmh::ALIOTH_APPS_RSC_DRV2) };
    let layout = rpmh::RscLayout::for_version(id)?;
    let tcs = rpmh::ALIOTH_APPS_RSC_DRV2 + rpmh::ALIOTH_TCS_OFFSET;
    // SAFETY: TCS registers of that window; `send_active` refuses a TCS in use
    // and this runs on the main core alone.
    let read = |off: usize| unsafe { crate::mmio::read32(tcs + off) };
    // SAFETY: as above.
    let write = |off: usize, v: u32| unsafe { crate::mmio::write32(tcs + off, v) };
    rpmh::send_active(
        layout,
        rpmh::ALIOTH_ACTIVE_TCS,
        cmds,
        read,
        write,
        RPMH_POLLS,
    )
}

fn cmd_db(off: usize) -> u8 {
    // SAFETY: the parser bounds `off` by the reserved cmd_db region, which is
    // mapped and only read.
    unsafe { ((rpmh::ALIOTH_CMD_DB_BASE + off) as *const u8).read_volatile() }
}

impl Hw for Phone {
    fn read(&mut self, at: Reg) -> u32 {
        // SAFETY: `at` names a register block of this chip in the identity
        // mapped device memory; the driver reads a block only with its clock
        // running.
        unsafe { crate::mmio::read32(base(at.block) + at.offset as usize) }
    }

    fn write(&mut self, at: Reg, value: u32) {
        // SAFETY: as for `read`; the driver owns these blocks while it runs.
        unsafe { crate::mmio::write32(base(at.block) + at.offset as usize, value) };
        // SAFETY: a barrier with no memory operands.
        unsafe { core::arch::asm!("dsb sy", options(nostack)) };
    }

    fn delay_us(&mut self, us: u32) {
        let end = now_us() + u64::from(us);
        while now_us() < end {
            core::hint::spin_loop();
        }
        // The console scrolls over the mark: draw it again now and then.
        if self.under.is_some() && now_us() - self.drawn_at > 100_000 {
            self.draw_mark();
        }
    }

    fn level_nom(&mut self, resource: &str) -> bool {
        let Ok(levels) = rpmh::cmd_db_levels(rpmh::ALIOTH_CMD_DB_SIZE, cmd_db, resource) else {
            return false;
        };
        let Some(index) = levels.levels().iter().position(|&l| l >= NOM) else {
            return false;
        };
        rpmh_send(&[(levels.addr, index as u32)]).is_ok()
    }

    fn rail(&mut self, resource: &str, millivolts: u32, on: bool) -> bool {
        let Ok(at) = rpmh::cmd_db_lookup(rpmh::ALIOTH_CMD_DB_SIZE, cmd_db, resource) else {
            return false;
        };
        let cmds = rpmh::ldo_on_cmds(at, millivolts);
        if on {
            rpmh_send(&cmds).is_ok()
        } else {
            // The enable alone, off.
            rpmh_send(&[(cmds[2].0, 0)]).is_ok()
        }
    }

    fn mark(&mut self, on: bool) {
        ON.store(on, Ordering::Release);
        if on {
            self.under = Some(save(MARK_X, MARK_Y, MARK, MARK));
            self.draw_mark();
        } else if let Some(under) = self.under.take() {
            paint(MARK_X, MARK_Y, MARK, MARK, |x, y| {
                under[(y * MARK + x) as usize]
            });
        }
    }
}

/// A camera has power.
static ON: AtomicBool = AtomicBool::new(false);

/// Holds every camera in reset, if one has power: for a stalled main loop, a
/// panic and before a restart. It waits for nothing.
pub fn quiesce() {
    if ON.load(Ordering::Acquire) {
        for sensor in Sensor::ALL {
            let io = base(Block::TlmmNorth) + usize::from(sensor.desc().reset) * 0x1000 + 4;
            // SAFETY: the pin's output register, mapped; it matters only for a
            // pin that is driven, which only the camera's own code does.
            unsafe { crate::mmio::write32(io, 0) };
        }
    }
}

impl Phone {
    fn draw_mark(&mut self) {
        let red = rgb_word(0xff, 0, 0);
        paint(MARK_X, MARK_Y, MARK, MARK, |_, _| red);
        self.drawn_at = now_us();
    }
}

struct Frames(usize);

impl Frames {
    fn take() -> Result<Frames, Error> {
        let layout = Block_::from_size_align(BUFFER_BYTES as usize, PAGE as usize)
            .map_err(|_| Error::Memory)?;
        let at = FRAMES.get_or(|| {
            // SAFETY: the size is not zero.
            unsafe { alloc_zeroed(layout) as usize }
        });
        if at == 0 {
            return Err(Error::Memory);
        }
        Ok(Frames(at))
    }
}

impl Frames {
    /// No picture is kept once the camera is off.
    fn blank(&mut self) {
        // SAFETY: the whole of our buffer; the device is stopped, and one that
        // was not only writes it.
        unsafe { core::ptr::write_bytes(self.0 as *mut u8, 0, BUFFER_BYTES as usize) };
        self.flush(0, BUFFER_BYTES);
    }
}

impl Memory for Frames {
    fn phys(&self) -> u64 {
        // The kernel's mapping is the identity.
        self.0 as u64
    }

    fn len(&self) -> u64 {
        BUFFER_BYTES
    }

    fn write(&mut self, at: u64, data: &[u8]) {
        let end = at.saturating_add(data.len() as u64);
        if end <= BUFFER_BYTES {
            // SAFETY: inside the buffer; the device only writes it.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    (self.0 + at as usize) as *mut u8,
                    data.len(),
                )
            };
        }
    }

    fn read(&mut self, at: u64, into: &mut [u8]) {
        let end = at.saturating_add(into.len() as u64);
        if end <= BUFFER_BYTES {
            // SAFETY: inside the buffer; the bytes are plain data.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    (self.0 + at as usize) as *const u8,
                    into.as_mut_ptr(),
                    into.len(),
                )
            };
        }
    }

    fn flush(&mut self, at: u64, len: u64) {
        let end = at.saturating_add(len).min(BUFFER_BYTES);
        crate::mmu::clean_invalidate_range(self.0 + at as usize, self.0 + end as usize);
    }
}

/// A table inside this image (feature `cam-tables-embedded`).
#[allow(unused_variables)]
fn embedded(name: &str) -> Option<&'static [u8]> {
    #[cfg(feature = "cam-tables-embedded")]
    {
        macro_rules! files {
            ($($file:literal)*) => {
                match name {
                    $($file => return Some(include_bytes!(concat!(env!("BMLLM_CAM_TABLES"), "/", $file))),)*
                    _ => {}
                }
            };
        }
        files!("imx582.tab" "s5k3t2.tab" "imx355.tab" "s5k5e9.tab");
    }
    None
}

/// The table inside this image, else reads `/camera/<file>` from the model disk (`bmllm.models=dsu`) and checks
/// it. The files are made on the owner's machine by `tools/phase37`.
pub fn load(sensor: Sensor) -> Result<Table, &'static str> {
    if let Some(bytes) = embedded(sensor.desc().file) {
        return Table::parse(bytes, sensor).map_err(|_| "the table is refused");
    }
    let path = alloc::format!("/camera/{}", sensor.desc().file);
    let bytes = crate::ufs_dsu::with_store(|store| {
        let len = store.size(&path).map_err(|_| "no table on the disk")?;
        if len > MAX_TABLE_BYTES as u64 {
            return Err("the table is too large");
        }
        let mut data = alloc::vec![0; len as usize];
        let mut at = 0;
        while at < data.len() {
            match store.read_at(&path, at as u64, &mut data[at..]) {
                Ok(0) | Err(_) => return Err("the table cannot be read"),
                Ok(n) => at += n,
            }
        }
        Ok(data)
    })??;
    Table::parse(&bytes, sensor).map_err(|_| "the table is refused")
}

/// A sensor streaming, for whoever wants pictures. The mark is up while it is
/// open. Drop does not stop it: call [`Live::close`].
pub struct Live {
    phone: Phone,
    frames: Frames,
    stream: Stream,
}

impl Live {
    pub fn open(request: &Request, table: Table, say: &mut Say<'_>) -> Result<Live, Error> {
        let mut phone = Phone::new();
        let mut frames = Frames::take()?;
        let stream = Stream::open(
            &mut phone,
            &mut frames,
            request.sensor,
            table,
            request.options,
            say,
        )?;
        Ok(Live {
            phone,
            frames,
            stream,
        })
    }

    /// A picture no older than the call, upright, of at most `max_pixels`.
    pub fn picture(&mut self, max_pixels: usize) -> Result<Rgb, Error> {
        // Drop what waited, then take the next.
        let _ = self.stream.picture(1);
        for _ in 0..1000 {
            if self.stream.poll(&mut self.phone, &mut self.frames)? {
                if let Some(picture) = self.stream.picture(max_pixels) {
                    return picture;
                }
            }
            self.phone.delay_us(2000);
        }
        Err(Error::NoFrame)
    }

    /// The newest picture if a frame finished since the last call. One look,
    /// no waiting; an error means: close.
    pub fn try_picture(&mut self, max_pixels: usize) -> Result<Option<Rgb>, Error> {
        if !self.stream.poll(&mut self.phone, &mut self.frames)? {
            // Keeps the mark on the screen.
            self.phone.delay_us(1);
            return Ok(None);
        }
        self.stream.picture(max_pixels).transpose()
    }

    /// Lines, gain in 1/256 and the last measured brightness of 0..=239.
    pub fn exposure(&self) -> Option<(u32, u32, u32)> {
        self.stream.exposure()
    }

    pub fn dropped(&self) -> u64 {
        self.stream.dropped()
    }

    pub fn close(mut self) -> Result<(), Error> {
        let closed = self.stream.close(&mut self.phone);
        self.frames.blank();
        closed
    }
}

/// Draws the picture below the mark, leaves it a while and puts back what was
/// there.
fn show(phone: &mut Phone, rgb: &Rgb) {
    let (w, h) = (rgb.width as u32, rgb.height as u32);
    let y0 = MARK_Y + MARK + 8;
    let under = save(0, y0, w, h);
    paint(0, y0, w, h, |x, y| {
        let at = (y as usize * rgb.width + x as usize) * 3;
        rgb_word(rgb.data[at], rgb.data[at + 1], rgb.data[at + 2])
    });
    phone.delay_us(SHOW_US);
    let across = w.min(FB_WIDTH);
    paint(0, y0, w, h, |x, y| under[(y * across + x) as usize]);
}

fn frame(request: &Request, table: Table, say: &mut Say<'_>) -> Result<(), Error> {
    let mut phone = Phone::new();
    let mut frames = Frames::take()?;
    let mut taken = None;
    capture(
        &mut phone,
        &mut frames,
        request.sensor,
        table,
        request.options,
        1,
        MAX_PICTURE,
        &mut |_, rgb| taken = Some(rgb),
        say,
    )?;
    let rgb = taken.ok_or(Error::NoFrame)?;
    say(format_args!(
        "a picture of {}x{}: on the screen for {} s",
        rgb.width,
        rgb.height,
        SHOW_US / 1_000_000
    ));
    // How bright, never what.
    let (sum, low, high) = rgb.data.iter().fold((0u64, 255, 0), |(s, l, h), &v| {
        (s + u64::from(v), v.min(l), v.max(h))
    });
    say(format_args!(
        "its brightness: {} of 255 on average, {low} to {high}",
        sum / rgb.data.len().max(1) as u64
    ));
    // The sensor is off again; the mark stays up while the picture shows.
    phone.mark(true);
    show(&mut phone, &rgb);
    phone.mark(false);
    Ok(())
}

fn demands(request: &Request, table: Table, say: &mut Say<'_>) -> Result<(), Error> {
    let mut live = Live::open(request, table, say)?;
    let mut run = || -> Result<(), Error> {
        for n in 0..DEMANDS {
            let start = now_us();
            let rgb = live.picture(MAX_PICTURE)?;
            say(format_args!(
                "demand {n}: {}x{} in {} ms",
                rgb.width,
                rgb.height,
                (now_us() - start) / 1000
            ));
            live.phone.delay_us(DEMAND_GAP_US);
        }
        Ok(())
    };
    let result = run();
    say(format_args!("{} old frames dropped", live.dropped()));
    let back = live.close();
    if let Err(e) = &back {
        say(format_args!("NOT ALL PUT BACK: {e}"));
    }
    result.and(back)
}

/// Runs one step of `bmllm.cam`, saying what it does.
pub fn run(request: &Request, say: &mut Say<'_>) {
    let sensor = request.sensor;
    let table = match request.step {
        Step::Look | Step::Pattern => None,
        _ => match load(sensor) {
            Ok(table) => Some(table),
            Err(why) => return say(format_args!("{why}; nothing touched")),
        },
    };
    let mut phone = Phone::new();
    let result = match (request.step, table) {
        (Step::Look, _) => {
            look(&mut phone, sensor, say);
            Ok(())
        }
        (Step::Pattern, _) => Frames::take().and_then(|mut frames| {
            let got = test_pattern(
                &mut phone,
                &mut frames,
                sensor,
                request.options.allow_open_smmu,
                say,
            )?;
            say(format_args!(
                "a frame after {} polls, {} bytes past it, first bytes {:02x?}",
                got.polls, got.spill, got.first
            ));
            Ok(())
        }),
        (Step::Identify, Some(table)) => identify(&mut phone, sensor, &table, say).map(|_| ()),
        (Step::Frame, Some(table)) => frame(request, table, say),
        (Step::Frames, Some(table)) => demands(request, table, say),
        _ => Ok(()),
    };
    match result {
        Ok(()) => say(format_args!("step done")),
        Err(e) => say(format_args!("step failed: {e}")),
    }
}
