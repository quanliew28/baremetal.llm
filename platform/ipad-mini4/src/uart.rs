//! Console output: the screen and the USB serial port.

use core::fmt;

pub fn write_str(s: &str) {
    screen_console::write_str(s);
    crate::usb::write_str(s);
}

/// Formatted print used by the kernel's `print!`.
pub fn print(args: fmt::Arguments<'_>) {
    struct Sink;
    impl fmt::Write for Sink {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            write_str(s);
            Ok(())
        }
    }
    let _ = fmt::Write::write_fmt(&mut Sink, args);
}

#[derive(Clone, Copy, Debug, Default)]
pub struct IpadConsole;

impl platform_api::Console for IpadConsole {
    fn write_str(&mut self, s: &str) {
        write_str(s);
    }
}
