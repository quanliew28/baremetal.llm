//! Starts another kernel without the iPad's boot chain: the second core waits
//! in a small loop with its MMU off, as it did in m1n1, the device tree says
//! where, and this core jumps into the new image.

use crate::storage::Room;
use crate::uart::print;
use crate::{loader::Area, mmu, props, usb};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use platform_qemu_virt::{cpu, worker};

/// The longest boot arguments a host can set.
pub const ARGS: usize = 512;
const MAGIC: &[u8] = b"ARM\x64";

static DTB: AtomicUsize = AtomicUsize::new(0);
static DTB_LEN: AtomicUsize = AtomicUsize::new(0);

pub fn set_dtb(address: usize, len: usize) {
    DTB_LEN.store(len, Ordering::Relaxed);
    DTB.store(address, Ordering::Release);
}

/// Changes bytes of the device tree that the next kernel will read.
fn edit(path: &[&str], name: &str, change: impl FnOnce(&mut [u8]) -> bool) -> bool {
    let (start, len) = (DTB.load(Ordering::Acquire), DTB_LEN.load(Ordering::Relaxed));
    if start == 0 {
        return false;
    }
    // SAFETY: the parsed device tree, which is kept out of the heap. This runs
    // on the main core outside of `boot`, and no slice of it is held then.
    let dtb = unsafe { core::slice::from_raw_parts_mut(start as *mut u8, len) };
    let Some(Range {
        start: from,
        end: to,
    }) = props::find(dtb, path, name)
    else {
        return false;
    };
    let done = change(&mut dtb[from..to]);
    mmu::clean_range(start + from, start + to);
    done
}

/// Copies a value of the device tree; its length, if there is such a value and
/// it fits.
pub fn property(path: &[&str], name: &str, out: &mut [u8]) -> Option<usize> {
    let (start, len) = (DTB.load(Ordering::Acquire), DTB_LEN.load(Ordering::Relaxed));
    if start == 0 {
        return None;
    }
    // SAFETY: the parsed device tree, which is kept out of the heap. Only
    // `edit` changes it, on this same core.
    let dtb = unsafe { core::slice::from_raw_parts(start as *const u8, len) };
    let value = &dtb[props::find(dtb, path, name)?];
    out.get_mut(..value.len())?.copy_from_slice(value);
    Some(value.len())
}

/// Puts new boot arguments over the old, as far as those reach.
pub fn set_args(args: &str) -> bool {
    edit(&["chosen"], "bootargs", |old| {
        if args.len() >= old.len() {
            return false;
        }
        old.fill(0);
        old[..args.len()].copy_from_slice(args.as_bytes());
        true
    })
}

/// Memory that an image needs, from its header; `None` for anything else.
pub fn image_size(image: &[u8]) -> Option<usize> {
    let size = u64::from_le_bytes(image.get(16..24)?.try_into().ok()?) as usize;
    (image.get(56..60)? == MAGIC && size >= image.len() && size <= 256 << 20).then_some(size)
}

core::arch::global_asm!(
    r#"
.section .text.ipad_reload, "ax"
.balign 8
// The waiting loop: x0 = the word that will hold the address to go to. It is
// copied, so it must not name anything outside itself.
.global ipad_pen
ipad_pen:
    msr daifset, #15
    mrs x1, sctlr_el1
    bic x1, x1, #1              // MMU
    bic x1, x1, #4              // data cache
    msr sctlr_el1, x1
    isb
    tlbi vmalle1
    dsb sy
    isb
    mov x3, #1
    str x3, [x0, #8]            // here
    dsb sy
1:  wfe
    ldr x2, [x0]
    cbz x2, 1b
    ic iallu
    dsb sy
    isb
    br x2
.global ipad_pen_end
ipad_pen_end:

// x0 = device tree, x1 = image
.global ipad_jump
ipad_jump:
    msr daifset, #15
    dsb sy
    mrs x2, sctlr_el1
    bic x2, x2, #1
    bic x2, x2, #4
    msr sctlr_el1, x2
    isb
    tlbi vmalle1
    ic iallu
    dsb sy
    isb
    mov x4, x1
    mov x1, xzr
    mov x2, xzr
    mov x3, xzr
    br x4
"#
);

unsafe extern "C" {
    fn ipad_pen(word: usize) -> !;
    static ipad_pen_end: u8;
    fn ipad_jump(dtb: usize, image: usize) -> !;
}

/// The waiting loop's page: the address word, the "here" word, and the code
/// from [`CODE`] on.
const PEN: usize = 4096;
const CODE: usize = 256;

/// Starts the arm64 Image in `file`. Comes back only if it is none, or if
/// there is no memory.
pub fn start(file: &Room) {
    let Some(size) = image_size(file.bytes()) else {
        print(format_args!("BMLLM: LOAD refused: not a kernel image\n"));
        return;
    };
    let (Some(mut image), Some(mut pen)) = (Room::new(size), Room::new(PEN)) else {
        print(format_args!(
            "BMLLM: LOAD refused: no memory for the kernel\n"
        ));
        return;
    };
    image.push(file.bytes());
    let code = ipad_pen as *const () as usize;
    let code_len = &raw const ipad_pen_end as usize - code;
    assert!(CODE + code_len <= PEN);
    pen.push(&[0; CODE]);
    // SAFETY: the loop's own instructions, between its two labels.
    pen.push(unsafe { core::slice::from_raw_parts(code as *const u8, code_len) });
    crate::backlight::set(100);
    let (image_at, pen_at) = (image.address(), pen.address());
    core::mem::forget((image, pen));

    let two = worker::online_mask() & 2 != 0;
    if two {
        // The new kernel starts the second core from here, not from m1n1.
        let word = (pen_at as u64).to_be_bytes();
        let told = edit(&["cpus", "cpu@1"], "cpu-release-addr", |old| {
            old.len() == 8 && {
                old.copy_from_slice(&word);
                true
            }
        });
        if !told {
            print(format_args!("BMLLM: LOAD refused: no cpu-release-addr\n"));
            return;
        }
    }
    // It would go on writing to its memory, which is the new kernel's then.
    if let Err(e) = crate::gpu::bus::power_off() {
        print(format_args!("BMLLM: LOAD: the GPU stays on: {e:x?}\n"));
    }
    if two && !park(pen_at) {
        print(format_args!(
            "BMLLM: LOAD refused: the second core does not answer; restart the iPad\n"
        ));
        return;
    }
    print(format_args!("BMLLM: LOAD starting the new kernel\n"));
    usb::drain(200_000);
    usb::stop();
    screen_console::suspend();
    // Nothing of the old kernel may be in a cache over the memory that the new
    // one uses before it has its own MMU on.
    mmu::clean_invalidate_range(image_at, image_at + size);
    let dtb = DTB.load(Ordering::Acquire);
    mmu::clean_invalidate_range(dtb, dtb + DTB_LEN.load(Ordering::Relaxed));
    mmu::ic_iallu();
    mmu::dsb_sy();

    // SAFETY: the image has the arm64 header and lies in memory of its own
    // with all it says it needs, cleaned to memory, as is the device tree.
    unsafe { ipad_jump(dtb, image_at) }
}

/// The waiting loop that the second core is to go to.
static PEN_AT: AtomicUsize = AtomicUsize::new(0);
static PARKED: AtomicBool = AtomicBool::new(false);

/// Sends the second core to the waiting loop, from the worker pool or from
/// [`crate::rescue`]; false if it does not go.
fn park(pen_at: usize) -> bool {
    mmu::clean_invalidate_range(pen_at, pen_at + PEN);
    mmu::ic_iallu();
    mmu::dsb_sy();
    PEN_AT.store(pen_at, Ordering::Release);
    // SAFETY: this kernel ends here, or stays in `rescue`; it calculates
    // nothing any more.
    unsafe { worker::send_away(1, &park_if_asked) };
    let parked = crate::mmio::wait(2_000_000, || PARKED.load(Ordering::Acquire));
    crate::mmio::delay_us(100_000);
    parked
}

/// The second core's way out of this kernel, once [`start`] made one.
pub fn park_if_asked() {
    let pen_at = PEN_AT.load(Ordering::Acquire);
    if pen_at != 0 && cpu::read_mpidr() & 0xFF == 1 {
        PARKED.store(true, Ordering::Release);
        // SAFETY: the copied loop, cleaned to memory; this core never comes
        // back to the old kernel.
        unsafe {
            let pen: unsafe extern "C" fn(usize) -> ! = core::mem::transmute(pen_at + CODE);
            pen(pen_at)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn takes_only_an_arm64_image() {
        let mut image = vec![0u8; 128];
        image[16..24].copy_from_slice(&4096u64.to_le_bytes());
        assert_eq!(image_size(&image), None);
        image[56..60].copy_from_slice(MAGIC);
        assert_eq!(image_size(&image), Some(4096));
        image[16..24].copy_from_slice(&100u64.to_le_bytes());
        assert_eq!(image_size(&image), None);
        image[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
        assert_eq!(image_size(&image), None);
        assert_eq!(image_size(&image[..40]), None);
    }
}
