//! The Files page: what it shows of the shared files and the USB disk, and
//! what a tap does there. It is there only when the platform has a
//! [`FilesHost`](crate::files_host::FilesHost).

use super::{App, HitAction, Screen, SystemView};
use crate::files_host::{DiskState, DiskWish, FileRow, FilesStatus};
use crate::input::confirm::ConfirmOutcome;
use crate::screens;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Between two looks at the files: progress moves a few times a second.
const POLL_NS: u64 = 400_000_000;

#[derive(Debug, Default)]
pub(crate) struct FilesView {
    /// The folder shown; `""` is the root.
    pub path: String,
    /// The `after` name of each page back from this one.
    pub cursors: Vec<String>,
    pub rows: Vec<FileRow>,
    /// There is a page after this one.
    pub more: bool,
    pub status: Option<FilesStatus>,
    /// The name of the chosen file in this folder.
    pub selected: Option<String>,
    /// What was last done or refused, and whether it was refused.
    pub message: Option<(String, bool)>,
    next_poll_ns: u64,
}

/// `name` in the folder `dir`.
fn join(dir: &str, name: &str) -> String {
    match dir {
        "" => String::from(name),
        _ => format!("{dir}/{name}"),
    }
}

impl FilesView {
    pub fn selected_row(&self) -> Option<&FileRow> {
        let name = self.selected.as_deref()?;
        self.rows.iter().find(|r| r.name == name)
    }

    /// What the delete button removes: the chosen file, else the open folder
    /// unless it is one that must stay.
    pub fn doomed(&self) -> Option<(String, bool)> {
        match self.selected_row() {
            Some(row) if row.busy => None,
            Some(row) => Some((join(&self.path, &row.name), row.directory)),
            None if self.path.contains('/') => Some((self.path.clone(), true)),
            // The top folder `USB disk` cannot be removed.
            None if !self.path.is_empty() && self.path != "USB disk" => {
                Some((self.path.clone(), true))
            }
            None => None,
        }
    }

    pub fn loadable(&self) -> Option<&FileRow> {
        self.selected_row().filter(|row| {
            !row.directory
                && row.name.len() > 5
                && row.name.as_bytes()[row.name.len() - 5..].eq_ignore_ascii_case(b".gguf")
        })
    }

    fn open(&mut self, path: String) {
        self.path = path;
        self.cursors.clear();
        self.selected = None;
    }

    fn up(&mut self) {
        let parent = match self.path.rsplit_once('/') {
            Some((parent, _)) => String::from(parent),
            None => String::new(),
        };
        self.open(parent);
    }

    /// Everything that changes which buttons and rows there are.
    fn shape(&self) -> Shape<'_> {
        let status = self.status.as_ref();
        (
            self.rows
                .iter()
                .map(|r| (r.name.as_str(), r.directory, r.busy))
                .collect(),
            self.more,
            status.map_or(Vec::new(), |s| s.uploads.iter().map(|u| u.id).collect()),
            status.and_then(|s| s.disk.as_ref().map(|d| (d.state, d.why))),
            status.is_some(),
        )
    }
}

/// Rows, a next page, upload ids, the disk, and whether there is a state.
type Shape<'a> = (
    Vec<(&'a str, bool, bool)>,
    bool,
    Vec<u32>,
    Option<(DiskState, Option<&'static str>)>,
    bool,
);

impl App {
    pub(crate) fn has_files(&self) -> bool {
        self.cfg.files_host.is_some()
    }

    fn on_files_page(&self) -> bool {
        self.screen == Screen::System && self.system_view == SystemView::Files && self.has_files()
    }

    pub(crate) fn files_entered(&mut self) {
        self.files.message = None;
        self.files.selected = None;
        self.refresh_files();
    }

    /// Looks again, a few times a second while the page is up.
    pub(super) fn poll_files(&mut self) {
        if self.on_files_page() && self.now_ns >= self.files.next_poll_ns {
            self.refresh_files();
        }
    }

    /// Reads one page of the folder and the state, and redraws what differs.
    fn refresh_files(&mut self) {
        self.files.next_poll_ns = self.now_ns.saturating_add(POLL_NS);
        let layout = self.last_layout;
        let web = self.web_line.is_some();
        let Some(host) = self.cfg.files_host.as_mut() else {
            return;
        };
        // Held by someone else now: the next look will do.
        let Ok(status) = host.status() else {
            return;
        };
        let per_page = layout.map_or(8, |l| screens::files::rows_per_page(&l, &status, web));
        let view = &mut self.files;
        let after = view.cursors.last().map(String::as_str);
        let mut lost = None;
        let mut rows = match host.list(&view.path, after, per_page + 1) {
            Ok(rows) => rows,
            Err(why) => {
                if view.path.is_empty() {
                    Vec::new()
                } else {
                    // The folder went away: back to the top.
                    lost = Some(String::from(why));
                    view.open(String::new());
                    host.list("", None, per_page + 1).unwrap_or_default()
                }
            }
        };
        // A page that emptied leaves the one before it.
        if rows.is_empty() && !view.cursors.is_empty() {
            view.cursors.pop();
            let after = view.cursors.last().map(String::as_str);
            rows = host
                .list(&view.path, after, per_page + 1)
                .unwrap_or_default();
        }
        let more = rows.len() > per_page;
        rows.truncate(per_page);
        let new = FilesView {
            path: view.path.clone(),
            rows,
            more,
            status: Some(status),
            ..FilesView::default()
        };
        let same_shape = lost.is_none() && new.shape() == view.shape();
        let same = same_shape && new.rows == view.rows && new.status == view.status;
        if same {
            return;
        }
        view.rows = new.rows;
        view.more = new.more;
        view.status = new.status;
        if view.selected_row().is_none() {
            view.selected = None;
        }
        if let Some(why) = lost {
            view.message = Some((why, true));
        }
        match layout {
            // Only numbers moved: the buttons stay where they are.
            Some(layout) if same_shape => {
                let rect = screens::files::numbers_rect(&layout, self);
                self.mark_rect(rect);
            }
            _ => {
                self.confirm.cancel();
                self.dirty_full = true;
            }
        }
    }

    fn files_say(&mut self, text: String, error: bool) {
        self.files.message = Some((text, error));
        self.dirty_full = true;
    }

    /// True when this is the second tap on the button; the first arms it.
    fn files_confirmed(&mut self, action: HitAction) -> bool {
        let Some(rect) = self
            .hits
            .iter()
            .find(|h| h.action == action)
            .map(|h| h.rect)
        else {
            return false;
        };
        let outcome = self.confirm.on_tap(rect, self.now_ns);
        // The button, and one that was armed before.
        self.dirty_full = true;
        outcome == ConfirmOutcome::Confirmed
    }

    pub(super) fn handle_files_hit(&mut self, action: HitAction) {
        if !self.on_files_page() {
            return;
        }
        match action {
            HitAction::FilesRow(index) => {
                let Some(row) = self.files.rows.get(index).cloned() else {
                    return;
                };
                self.confirm.cancel();
                self.files.message = None;
                if row.directory {
                    let path = join(&self.files.path, &row.name);
                    self.files.open(path);
                    self.files.rows.clear();
                    self.refresh_files();
                } else if self.files.selected.as_deref() == Some(&row.name) {
                    self.files.selected = None;
                } else {
                    self.files.selected = Some(row.name);
                }
                self.dirty_full = true;
            }
            HitAction::FilesUp => {
                self.confirm.cancel();
                self.files.message = None;
                self.files.up();
                self.refresh_files();
                self.dirty_full = true;
            }
            HitAction::FilesPrev | HitAction::FilesNext => {
                self.confirm.cancel();
                if action == HitAction::FilesPrev {
                    self.files.cursors.pop();
                } else if let Some(last) = self.files.rows.last().filter(|_| self.files.more) {
                    self.files.cursors.push(last.name.clone());
                }
                self.files.selected = None;
                self.refresh_files();
                self.dirty_full = true;
            }
            HitAction::FilesDelete => {
                let Some((path, directory)) = self.files.doomed() else {
                    return;
                };
                if !self.files_confirmed(action) {
                    return;
                }
                let own = self.files.selected.is_none();
                let done = match self.cfg.files_host.as_mut() {
                    Some(host) => host.remove(&path, directory),
                    None => return,
                };
                match done {
                    Ok(()) => {
                        self.files.selected = None;
                        if own {
                            self.files.up();
                        }
                        self.files_say(format!("Deleted {path}"), false);
                    }
                    Err(why) => self.files_say(String::from(why), true),
                }
                self.refresh_files();
            }
            HitAction::FilesCancel(upload) => {
                if !self.files_confirmed(action) {
                    return;
                }
                let done = match self.cfg.files_host.as_mut() {
                    Some(host) => host.cancel(upload),
                    None => return,
                };
                match done {
                    Ok(()) => self.files_say(String::from("The upload was cancelled."), false),
                    Err(why) => self.files_say(String::from(why), true),
                }
                self.refresh_files();
            }
            HitAction::FilesDisk(wish) => {
                if wish.destroys() && !self.files_confirmed(action) {
                    return;
                }
                self.files_disk(wish);
            }
            HitAction::FilesLoad => {
                if self.files.loadable().is_some() && self.files_confirmed(action) {
                    self.files_load();
                }
            }
            _ => {}
        }
    }

    fn files_disk(&mut self, wish: DiskWish) {
        self.confirm.cancel();
        let done = match self.cfg.files_host.as_mut() {
            Some(host) => host.disk(wish),
            None => return,
        };
        match done {
            Ok(()) => self.files.message = None,
            Err(why) => self.files.message = Some((String::from(why), true)),
        }
        self.dirty_full = true;
        self.refresh_files();
    }

    /// The chosen GGUF through the model switch of the Models page.
    fn files_load(&mut self) {
        let Some(row) = self.files.loadable() else {
            return;
        };
        let id = format!("files:{}", join(&self.files.path, &row.name));
        self.model_error = None;
        self.model_notice = None;
        self.refresh_models();
        let found = self.models_listing.as_ref().and_then(|listing| {
            let at = listing.entries.iter().position(|e| e.model_id == id)?;
            let entry = &listing.entries[at];
            Some((at, entry.supported, entry.note.clone()))
        });
        let (at, supported, note) = match found {
            Some(found) => found,
            None => {
                let why = self.model_error.clone().unwrap_or_else(|| {
                    String::from(
                        "The model list has no such model. A split model loads from its first part.",
                    )
                });
                return self.files_say(why, true);
            }
        };
        if !supported {
            let why = note.unwrap_or_else(|| String::from("This phone cannot run that model."));
            return self.files_say(why, true);
        }
        self.model_selected = at;
        self.model_detail = None;
        self.confirm_model_select();
        let (text, error) = match (&self.model_error, &self.model_notice) {
            (Some(why), _) => (why.clone(), true),
            (None, Some(notice)) => (notice.clone(), false),
            (None, None) => return,
        };
        self.files_say(text, error);
        self.refresh_files();
    }
}
