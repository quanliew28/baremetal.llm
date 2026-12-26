//! The chat screen's camera: opened by a press, closed by Take, Close, time,
//! leaving the chat, a model load, a reply or an error. A picture is kept in
//! memory until it goes with a question or is dropped.

use alloc::boxed::Box;
use alloc::format;

use super::{App, ChatRole, Screen};
use crate::camera::{Camera, NO_FRAME_NS, OPEN_LIMIT_NS, TAKE_PIXELS, VIEW_EVERY_NS};
use crate::engine::{BenchStatus, Media, Picture};

#[derive(Default)]
pub(super) struct CameraState {
    device: Option<Box<dyn Camera>>,
    live: Option<Live>,
}

struct Live {
    /// The first turn after opening, which may have taken seconds.
    since_ns: Option<u64>,
    frame_ns: u64,
    asked_ns: u64,
    view: Option<Picture>,
    taking: bool,
    view_pixels: usize,
}

impl App {
    /// Lets the chat screen offer a camera (`bmllm.camera=on`).
    pub fn set_camera(&mut self, camera: Box<dyn Camera>) {
        self.camera.device = Some(camera);
        self.dirty_full = true;
    }

    pub fn camera_open(&self) -> bool {
        self.camera.live.is_some()
    }

    /// There is a camera and the loaded model sees pictures.
    pub(crate) fn camera_offered(&self) -> bool {
        self.camera.device.is_some()
            && self.is_model_ready()
            && self.cfg.engine().is_some_and(|e| e.sees().is_some())
            && self.read_only_reason().is_none()
    }

    /// The live view: `None` while closed.
    pub(crate) fn camera_view(&self) -> Option<Option<&Picture>> {
        self.camera.live.as_ref().map(|live| live.view.as_ref())
    }

    /// A taken picture waits for its question.
    pub(crate) fn picture_waiting(&self) -> bool {
        matches!(self.media, Some(Media::Picture(_)))
    }

    /// The most pixels the view has room for.
    pub(crate) fn set_view_pixels(&mut self, pixels: usize) {
        if let Some(live) = &mut self.camera.live {
            live.view_pixels = pixels;
        }
    }

    pub(super) fn camera_press_open(&mut self) {
        if self.camera.live.is_some()
            || self.screen != Screen::Chat
            || !self.camera_offered()
            || self.engine_active
            || self.thermal_prompt_queued
            || self.ending
            || matches!(self.bench_status, BenchStatus::Running { .. })
        {
            return self.push_log("camera: not now");
        }
        // Before the camera has power: it can take a moment.
        if let Err(why) = self.load_media_file() {
            return self.camera_say(ChatRole::Error, why);
        }
        self.camera_drop();
        let Some(device) = &mut self.camera.device else {
            return;
        };
        if let Err(why) = device.open() {
            return self.camera_say(ChatRole::Error, &format!("camera: {why}"));
        }
        self.camera.live = Some(Live {
            since_ns: None,
            frame_ns: 0,
            asked_ns: 0,
            view: None,
            taking: false,
            view_pixels: 320 * 240,
        });
        self.push_log("camera: open");
        self.dirty_full = true;
    }

    /// Takes the next frame; only once something has been seen.
    pub(super) fn camera_press_take(&mut self) {
        match &mut self.camera.live {
            Some(live) if live.view.is_some() => live.taking = true,
            _ => self.push_log("camera: no picture to take yet"),
        }
    }

    /// Closes it and takes no picture. Nothing happens when it is not open.
    pub fn camera_close(&mut self) {
        if self.camera.live.take().is_none() {
            return;
        }
        if let Some(device) = &mut self.camera.device {
            device.close();
        }
        self.push_log("camera: closed");
        self.dirty_full = true;
    }

    /// Forgets a picture that waits for its question.
    pub(super) fn camera_drop(&mut self) {
        if self.picture_waiting() {
            self.media = None;
            self.push_log("camera: picture dropped");
            self.dirty_full = true;
        }
    }

    fn camera_say(&mut self, role: ChatRole, line: &str) {
        self.append_line(role, line);
        self.push_log(line);
        self.dirty_full = true;
    }

    /// One turn of the live view. Does not wait for a frame.
    pub(super) fn camera_tick(&mut self, now_ns: u64) {
        if self.camera.live.is_none() {
            return;
        }
        let may_stay = self.screen == Screen::Chat
            && self.camera_offered()
            && !self.engine_active
            && !self.ending;
        let Some(live) = &mut self.camera.live else {
            return;
        };
        let since = *live.since_ns.get_or_insert_with(|| {
            live.frame_ns = now_ns;
            now_ns
        });
        if !may_stay {
            return self.camera_close();
        }
        if now_ns.saturating_sub(since) >= OPEN_LIMIT_NS {
            self.camera_close();
            return self.camera_say(ChatRole::Meta, "(camera closed after 60 s)");
        }
        if !live.taking && now_ns.saturating_sub(live.asked_ns) < VIEW_EVERY_NS {
            return;
        }
        live.asked_ns = now_ns;
        let (taking, pixels) = (live.taking, live.view_pixels);
        let Some(device) = &mut self.camera.device else {
            return;
        };
        match device.picture(if taking { TAKE_PIXELS } else { pixels }) {
            Ok(Some(picture)) if taking => {
                self.camera_close();
                self.media = Some(Media::Picture(picture));
                self.camera_say(
                    ChatRole::Meta,
                    "(picture taken: it goes with your next question)",
                );
            }
            Ok(Some(picture)) => {
                live.frame_ns = now_ns;
                live.view = Some(picture);
                self.mark_conversation();
            }
            Ok(None) if now_ns.saturating_sub(live.frame_ns) >= NO_FRAME_NS => {
                self.camera_close();
                self.camera_say(ChatRole::Error, "camera: no frame came; closed");
            }
            Ok(None) => {}
            Err(why) => {
                self.camera_close();
                self.camera_say(ChatRole::Error, &format!("camera: {why}"));
            }
        }
    }
}
