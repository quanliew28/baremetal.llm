//! The boot words: `bmllm.cam=1..5`, `bmllm.cam_sensor=`, `bmllm.cam_mode=`,
//! `bmllm.cam_smmu=open`. Without `bmllm.cam` nothing happens.

use crate::{Options, Sensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Look,
    Identify,
    Pattern,
    Frame,
    Frames,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub step: Step,
    pub sensor: Sensor,
    pub options: Options,
}

impl Request {
    /// The chat screen's camera: `None` without `bmllm.camera=on`.
    /// `bmllm.cam_sensor=`, `bmllm.cam_mode=` and `bmllm.cam_smmu=` apply; the
    /// main camera unless another is named.
    pub fn live(bootargs: &str) -> Option<(Sensor, Options)> {
        let on = bootargs.split_whitespace().fold(false, |on, word| {
            match word.strip_prefix("bmllm.camera=") {
                Some(value) => value == "on",
                None => on,
            }
        });
        if !on {
            return None;
        }
        let mut options = Options {
            auto_exposure: true,
            ..Options::default()
        };
        let mut sensor = Sensor::Wide;
        for word in bootargs.split_whitespace() {
            match word.split_once('=') {
                Some(("bmllm.cam_sensor", v)) => sensor = Sensor::from_word(v)?,
                Some(("bmllm.cam_mode", n)) => options.mode = n.parse().ok(),
                Some(("bmllm.cam_smmu", v)) => options.allow_open_smmu = v == "open",
                _ => {}
            }
        }
        Some((sensor, options))
    }

    /// `Ok(None)` without `bmllm.cam`; a word that is not understood refuses
    /// the whole request. The last of a word wins.
    pub fn parse(bootargs: &str) -> Result<Option<Request>, &str> {
        let mut step = None;
        let mut sensor = Sensor::Wide;
        let mut options = Options::default();
        let mut bad = None;
        for word in bootargs.split_whitespace() {
            let Some((name, value)) = word.split_once('=') else {
                continue;
            };
            let understood = match name {
                "bmllm.cam" => {
                    step = match value {
                        "1" => Some(Step::Look),
                        "2" => Some(Step::Identify),
                        "3" => Some(Step::Pattern),
                        "4" => Some(Step::Frame),
                        "5" => Some(Step::Frames),
                        _ => None,
                    };
                    step.is_some() || value == "off" || value == "0"
                }
                "bmllm.cam_sensor" => Sensor::from_word(value).map(|s| sensor = s).is_some(),
                "bmllm.cam_mode" => value.parse().map(|n| options.mode = Some(n)).is_ok(),
                "bmllm.cam_smmu" => {
                    options.allow_open_smmu = value == "open";
                    value == "open"
                }
                _ => true,
            };
            if !understood {
                bad = Some(word);
            }
        }
        match (step, bad) {
            (_, Some(word)) => Err(word),
            (step, None) => Ok(step.map(|step| Request {
                step,
                sensor,
                options,
            })),
        }
    }
}
