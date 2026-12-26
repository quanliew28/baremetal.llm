//! The states of a voice conversation. It does nothing itself: the caller tells
//! it what happened and does what it answers.
//! docs/phase37/VOICE-CONVERSATION.md

/// How long the microphone's sound is dropped after speaking.
pub const TAIL_MS: u64 = 500;

const PERMISSION_MS: u64 = 30_000;
/// Above the longest utterance.
const LISTENING_MS: u64 = 70_000;
const ENDPOINT_MS: u64 = 5_000;
const TRANSCRIBING_MS: u64 = 60_000;
/// Since the last progress.
const THINKING_MS: u64 = 120_000;
const GENERATING_MS: u64 = 120_000;
const SPEAKING_MS: u64 = 70_000;
const STOPPING_MS: u64 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Idle,
    RequestingPermission,
    Listening,
    EndpointDetected,
    Transcribing,
    Thinking,
    GeneratingText,
    GeneratingAudio,
    Speaking,
    Interrupted,
    Cancelling,
    Error,
    Recovering,
}

impl State {
    /// The longest stay without progress. Idle has none.
    pub fn limit_ms(self) -> Option<u64> {
        Some(match self {
            Self::Idle => return None,
            Self::RequestingPermission => PERMISSION_MS,
            Self::Listening => LISTENING_MS,
            Self::EndpointDetected => ENDPOINT_MS,
            Self::Transcribing => TRANSCRIBING_MS,
            Self::Thinking => THINKING_MS,
            Self::GeneratingText | Self::GeneratingAudio => GENERATING_MS,
            Self::Speaking => SPEAKING_MS,
            Self::Interrupted | Self::Cancelling | Self::Error | Self::Recovering => STOPPING_MS,
        })
    }

    /// A model is at work, or its sound is being played.
    fn working(self) -> bool {
        matches!(
            self,
            Self::Transcribing
                | Self::Thinking
                | Self::GeneratingText
                | Self::GeneratingAudio
                | Self::Speaking
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    TalkPressed,
    TalkReleased,
    HandsFreeOn,
    HandsFreeOff,
    PermissionGranted,
    PermissionDenied,
    SpeechStart,
    SpeechEnd,
    TooLong,
    Silence,
    /// The recording was handed to the model.
    Submitted,
    Transcribed,
    /// The recording had no words.
    NoSpeech,
    TextStarted,
    /// Sound of the reply was queued for playing.
    SpeechQueued,
    PlaybackStarted,
    /// All the queued sound has been played.
    PlaybackDone,
    PlaybackFailed,
    /// No more text or sound will be made.
    ReplyDone,
    /// A token, or sound played: restarts the time limit.
    Progress,
    Cancel,
    /// What was told to stop has stopped.
    CancelDone,
    Failed,
    Recovered,
    Reset,
    MicLost,
}

/// What the caller is to do, in the order of the fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Actions {
    pub stop_playback: bool,
    /// Stop the model.
    pub stop_work: bool,
    /// Throw the recording away.
    pub discard: bool,
    pub open_mic: bool,
    pub close_mic: bool,
    /// Give the recording to the model, then say `Submitted`.
    pub submit: bool,
    /// Ask for the microphone.
    pub ask_permission: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Conversation {
    state: State,
    /// The last time of entering the state or of progress.
    since: u64,
    hands_free: bool,
    granted: bool,
    /// The talk button is down.
    held: bool,
    /// The reply is complete; queued sound waits or plays.
    reply_done: bool,
    queued: bool,
    deaf_until: u64,
    tail_ms: u64,
    turn: u32,
}

impl Default for Conversation {
    fn default() -> Self {
        Self::new(TAIL_MS)
    }
}

impl Conversation {
    /// Push-to-talk; hands-free only after `HandsFreeOn`.
    pub fn new(tail_ms: u64) -> Self {
        Self {
            state: State::Idle,
            since: 0,
            hands_free: false,
            granted: false,
            held: false,
            reply_done: false,
            queued: false,
            deaf_until: 0,
            tail_ms: tail_ms.min(10_000),
            turn: 0,
        }
    }

    pub fn state(&self) -> State {
        self.state
    }

    pub fn hands_free(&self) -> bool {
        self.hands_free
    }

    /// Goes up with each new recording. What is reported about an older one
    /// is to be dropped.
    pub fn turn(&self) -> u32 {
        self.turn
    }

    /// Whether the microphone is on: what an indicator shows.
    pub fn capture_active(&self) -> bool {
        match self.state {
            State::Listening => true,
            State::Idle | State::RequestingPermission | State::Error | State::Recovering => false,
            _ => self.hands_free && self.granted,
        }
    }

    /// Whether the microphone's sound is to be kept. Never while speaking, nor
    /// for the tail after it.
    pub fn accepts_sound(&self, now_ms: u64) -> bool {
        self.state == State::Listening && now_ms >= self.deaf_until
    }

    /// Acts on a time limit that has passed.
    pub fn tick(&mut self, now_ms: u64) -> Actions {
        let mut actions = Actions::default();
        let Some(limit) = self.state.limit_ms() else {
            return actions;
        };
        if now_ms.saturating_sub(self.since) < limit {
            return actions;
        }
        let mic = self.capture_active();
        match self.state {
            State::Listening | State::RequestingPermission => {
                actions.discard = self.state == State::Listening;
                self.enter(State::Idle, now_ms);
            }
            State::Error => self.enter(State::Recovering, now_ms),
            State::Recovering | State::Cancelling | State::Interrupted => {
                self.enter(State::Idle, now_ms);
            }
            _ => self.fail(now_ms, &mut actions),
        }
        self.mic_actions(mic, &mut actions);
        actions
    }

    /// An event that does not fit the state changes nothing.
    pub fn handle(&mut self, event: Event, now_ms: u64) -> Actions {
        let mut actions = Actions::default();
        let mic = self.capture_active();
        self.apply(event, now_ms, &mut actions);
        self.mic_actions(mic, &mut actions);
        actions
    }

    fn mic_actions(&self, before: bool, actions: &mut Actions) {
        let now = self.capture_active();
        actions.open_mic = now && !before;
        actions.close_mic = before && !now;
    }

    fn enter(&mut self, state: State, now_ms: u64) {
        if self.state == State::Speaking && state != State::Speaking {
            self.deaf_until = now_ms.saturating_add(self.tail_ms);
        }
        if state == State::Listening {
            self.turn = self.turn.wrapping_add(1);
            self.reply_done = false;
            self.queued = false;
        }
        if state == State::Idle {
            self.hands_free = false;
        }
        self.state = state;
        self.since = now_ms;
    }

    /// The turn is over.
    fn rest(&mut self, now_ms: u64) {
        let next = if self.hands_free {
            State::Listening
        } else {
            State::Idle
        };
        self.enter(next, now_ms);
    }

    /// Starts to listen, asking for the microphone first if need be.
    fn listen(&mut self, now_ms: u64, actions: &mut Actions) {
        if self.granted {
            self.enter(State::Listening, now_ms);
        } else {
            actions.ask_permission = true;
            self.enter(State::RequestingPermission, now_ms);
        }
    }

    fn fail(&mut self, now_ms: u64, actions: &mut Actions) {
        actions.stop_work = true;
        actions.stop_playback = true;
        actions.discard = true;
        self.hands_free = false;
        self.enter(State::Error, now_ms);
    }

    fn apply(&mut self, event: Event, now: u64, actions: &mut Actions) {
        use Event as E;
        use State as S;
        match event {
            E::TalkPressed => self.held = true,
            E::TalkReleased => self.held = false,
            _ => {}
        }
        match (self.state, event) {
            (S::Idle, E::HandsFreeOn) => {
                self.hands_free = true;
                self.listen(now, actions);
            }
            (S::RequestingPermission, E::HandsFreeOn) => self.hands_free = true,
            // Not while something is being stopped, nor without the microphone.
            (state, E::HandsFreeOn) => {
                let fits = state.working()
                    || matches!(state, S::Listening | S::EndpointDetected | S::Interrupted);
                self.hands_free |= fits && self.granted;
            }
            (state, E::HandsFreeOff) => {
                let was = core::mem::replace(&mut self.hands_free, false);
                if was && matches!(state, S::Listening | S::RequestingPermission) {
                    actions.discard = state == S::Listening;
                    self.enter(S::Idle, now);
                }
            }
            (state, E::MicLost) => {
                self.granted = false;
                self.hands_free = false;
                if matches!(state, S::Listening | S::RequestingPermission) {
                    actions.discard = state == S::Listening;
                    self.enter(S::Idle, now);
                }
            }
            (S::Idle, E::Reset) => {}
            (state, E::Reset) => {
                actions.stop_work = state.working() || state == S::Error;
                actions.stop_playback = actions.stop_work;
                actions.discard = true;
                self.enter(S::Idle, now);
            }
            (S::Idle, E::Cancel) => {}
            (S::Listening | S::RequestingPermission | S::EndpointDetected, E::Cancel) => {
                actions.discard = true;
                self.enter(S::Idle, now);
            }
            (state, E::Cancel) if state.working() || state == S::Interrupted => {
                actions.stop_work = true;
                actions.stop_playback = true;
                self.hands_free = false;
                self.enter(S::Cancelling, now);
            }
            (S::Error | S::Recovering, E::Cancel) => self.enter(S::Idle, now),
            (state, E::Failed) if !matches!(state, S::Idle | S::Error | S::Recovering) => {
                self.fail(now, actions);
            }

            (S::Idle, E::TalkPressed) => self.listen(now, actions),
            (S::RequestingPermission, E::PermissionGranted) => {
                self.granted = true;
                if self.held || self.hands_free {
                    self.enter(S::Listening, now);
                } else {
                    self.enter(S::Idle, now);
                }
            }
            (S::RequestingPermission, E::PermissionDenied) => self.enter(S::Idle, now),

            (S::Listening, E::TalkReleased) if !self.hands_free => {
                actions.submit = true;
                self.enter(S::EndpointDetected, now);
            }
            (S::Listening, E::SpeechEnd) if self.hands_free => {
                actions.submit = true;
                self.enter(S::EndpointDetected, now);
            }
            (S::Listening, E::TooLong) => {
                actions.submit = true;
                self.enter(S::EndpointDetected, now);
            }
            (S::Listening, E::SpeechStart) => self.since = now,
            (S::Listening, E::Silence) if self.hands_free => {
                actions.discard = true;
                self.enter(S::Idle, now);
            }

            (S::EndpointDetected, E::Submitted) => self.enter(S::Transcribing, now),
            (S::Transcribing, E::Transcribed) => self.enter(S::Thinking, now),
            (S::Transcribing, E::NoSpeech) => self.rest(now),
            (S::Thinking, E::TextStarted) => self.enter(S::GeneratingText, now),
            (S::Thinking | S::GeneratingText, E::SpeechQueued) => {
                self.queued = true;
                self.enter(S::GeneratingAudio, now);
            }
            (S::GeneratingAudio | S::Speaking, E::SpeechQueued) => {
                self.queued = true;
                self.since = now;
            }
            (S::GeneratingAudio, E::PlaybackStarted) => self.enter(S::Speaking, now),
            (S::GeneratingAudio | S::Speaking, E::PlaybackDone) => {
                self.queued = false;
                if self.reply_done {
                    self.rest(now);
                } else {
                    self.enter(S::GeneratingAudio, now);
                }
            }
            (S::GeneratingAudio | S::Speaking, E::PlaybackFailed) => self.fail(now, actions),
            (S::Thinking | S::GeneratingText, E::ReplyDone) => self.rest(now),
            (S::GeneratingAudio | S::Speaking, E::ReplyDone) => {
                self.reply_done = true;
                if !self.queued {
                    self.rest(now);
                }
            }
            (state, E::Progress) if state.working() => self.since = now,

            // Talking over the reply stops it.
            (state, E::TalkPressed) if state.working() => {
                actions.stop_work = true;
                actions.stop_playback = true;
                self.enter(S::Interrupted, now);
            }
            (S::Interrupted, E::CancelDone) => {
                if self.held || self.hands_free {
                    self.listen(now, actions);
                } else {
                    self.enter(S::Idle, now);
                }
            }
            (S::Cancelling, E::CancelDone) => self.enter(S::Idle, now),

            (S::Error, E::Recovered) => self.enter(S::Idle, now),
            (S::Recovering, E::Recovered) => self.enter(S::Idle, now),
            _ => {}
        }
    }
}
