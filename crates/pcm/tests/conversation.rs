mod common;

use common::Random;
use pcm::conversation::{Actions, Conversation, Event, State, TAIL_MS};

use Event as E;
use State as S;

const EVENTS: [Event; 25] = [
    E::TalkPressed,
    E::TalkReleased,
    E::HandsFreeOn,
    E::HandsFreeOff,
    E::PermissionGranted,
    E::PermissionDenied,
    E::SpeechStart,
    E::SpeechEnd,
    E::TooLong,
    E::Silence,
    E::Submitted,
    E::Transcribed,
    E::NoSpeech,
    E::TextStarted,
    E::SpeechQueued,
    E::PlaybackStarted,
    E::PlaybackDone,
    E::PlaybackFailed,
    E::ReplyDone,
    E::Progress,
    E::Cancel,
    E::CancelDone,
    E::Failed,
    E::Recovered,
    E::Reset,
];

/// Push-to-talk, brought to each state.
const PATHS: [(State, &[Event]); 13] = [
    (S::Idle, &[]),
    (S::RequestingPermission, &[E::TalkPressed]),
    (S::Listening, &[E::TalkPressed, E::PermissionGranted]),
    (
        S::EndpointDetected,
        &[E::TalkPressed, E::PermissionGranted, E::TalkReleased],
    ),
    (S::Transcribing, &[E::Submitted]),
    (S::Thinking, &[E::Submitted, E::Transcribed]),
    (
        S::GeneratingText,
        &[E::Submitted, E::Transcribed, E::TextStarted],
    ),
    (
        S::GeneratingAudio,
        &[E::Submitted, E::Transcribed, E::SpeechQueued],
    ),
    (
        S::Speaking,
        &[
            E::Submitted,
            E::Transcribed,
            E::SpeechQueued,
            E::PlaybackStarted,
        ],
    ),
    (S::Interrupted, &[E::Submitted, E::TalkPressed]),
    (S::Cancelling, &[E::Submitted, E::Cancel]),
    (S::Error, &[E::Submitted, E::Failed]),
    (S::Recovering, &[E::Submitted, E::Failed]),
];

fn brought_to(state: State) -> (Conversation, u64) {
    let mut c = Conversation::default();
    let mut now = 0;
    let index = PATHS.iter().position(|p| p.0 == state).unwrap();
    if index > 3 {
        for &e in PATHS[3].1 {
            c.handle(e, now);
        }
    }
    for &e in PATHS[index].1 {
        c.handle(e, now);
    }
    if state == S::Recovering {
        now = S::Error.limit_ms().unwrap();
        c.tick(now);
    }
    assert_eq!(c.state(), state);
    (c, now)
}

/// Where each state goes on each event of [`EVENTS`], then on `MicLost`;
/// a dot stays.
#[rustfmt::skip]
const TABLE: [(State, &str); 13] = [
    //                          the events, in order           mic lost
    (S::Idle,                 "R . R . . . . . . . . . . . . . . . . . . . . . . ."),
    (S::RequestingPermission, ". . . . L I . . . . . . . . . . . . . . I . X . I I"),
    (S::Listening,            ". D . . . . . . D . . . . . . . . . . . I . X . I I"),
    (S::EndpointDetected,     ". . . . . . . . . . T . . . . . . . . . I . X . I ."),
    (S::Transcribing,         "N . . . . . . . . . . H I . . . . . . . C . X . I ."),
    (S::Thinking,             "N . . . . . . . . . . . . G A . . . I . C . X . I ."),
    (S::GeneratingText,       "N . . . . . . . . . . . . . A . . . I . C . X . I ."),
    (S::GeneratingAudio,      "N . . . . . . . . . . . . . . S . X . . C . X . I ."),
    (S::Speaking,             "N . . . . . . . . . . . . . . . A X . . C . X . I ."),
    (S::Interrupted,          ". . . . . . . . . . . . . . . . . . . . C L X . I ."),
    (S::Cancelling,           ". . . . . . . . . . . . . . . . . . . . . I X . I ."),
    (S::Error,                ". . . . . . . . . . . . . . . . . . . . I . . I I ."),
    (S::Recovering,           ". . . . . . . . . . . . . . . . . . . . I . . I I ."),
];

fn letter(c: &str) -> Option<State> {
    Some(match c {
        "I" => S::Idle,
        "R" => S::RequestingPermission,
        "L" => S::Listening,
        "D" => S::EndpointDetected,
        "T" => S::Transcribing,
        "H" => S::Thinking,
        "G" => S::GeneratingText,
        "A" => S::GeneratingAudio,
        "S" => S::Speaking,
        "N" => S::Interrupted,
        "C" => S::Cancelling,
        "X" => S::Error,
        _ => return None,
    })
}

#[test]
fn every_state_against_every_event() {
    let mut wrong = Vec::new();
    for (state, row) in TABLE {
        let row: Vec<&str> = row.split(' ').collect();
        assert_eq!(row.len(), EVENTS.len() + 1);
        for (&event, &cell) in EVENTS.iter().chain([&E::MicLost]).zip(&row) {
            let (mut c, now) = brought_to(state);
            c.handle(event, now);
            let want = letter(cell).unwrap_or(state);
            if c.state() != want {
                wrong.push((state, event, c.state(), want));
            }
        }
    }
    assert!(wrong.is_empty(), "state, event, got, wanted: {wrong:?}");
}

#[test]
fn every_state_ends_in_idle_by_time_alone() {
    for (state, _) in TABLE {
        let (mut c, mut now) = brought_to(state);
        for _ in 0..3 {
            let Some(limit) = c.state().limit_ms() else {
                break;
            };
            let before = c.state();
            c.tick(now + limit - 1);
            assert_eq!(c.state(), before);
            now += limit;
            c.tick(now);
            assert_ne!(c.state(), before);
        }
        assert_eq!(c.state(), S::Idle, "{state:?}");
        assert!(!c.capture_active() && !c.hands_free());
    }
}

#[test]
fn a_lost_playback_does_not_leave_it_speaking() {
    let (mut c, now) = brought_to(S::Speaking);
    let actions = c.tick(now + 70_000);
    assert_eq!(c.state(), S::Error);
    assert!(actions.stop_playback && actions.stop_work);
}

#[test]
fn progress_restarts_the_limit() {
    let (mut c, _) = brought_to(S::GeneratingText);
    for n in 1..20 {
        c.handle(E::Progress, n * 100_000);
        c.tick(n * 100_000 + 119_999);
        assert_eq!(c.state(), S::GeneratingText);
    }
}

#[test]
fn a_spoken_reply_in_sentences() {
    let (mut c, _) = brought_to(S::GeneratingText);
    c.handle(E::SpeechQueued, 1);
    c.handle(E::PlaybackStarted, 2);
    c.handle(E::SpeechQueued, 3);
    // The queue ran dry while the text still grew.
    c.handle(E::PlaybackDone, 4);
    assert_eq!(c.state(), S::GeneratingAudio);
    c.handle(E::SpeechQueued, 5);
    // The reply is complete, the sound not yet played.
    c.handle(E::ReplyDone, 6);
    assert_eq!(c.state(), S::GeneratingAudio);
    c.handle(E::PlaybackStarted, 7);
    c.handle(E::PlaybackDone, 8);
    assert_eq!(c.state(), S::Idle);
}

#[test]
fn hands_free_does_not_hear_itself() {
    let mut c = Conversation::default();
    assert!(c.handle(E::HandsFreeOn, 0).ask_permission);
    assert!(!c.capture_active());
    assert!(c.handle(E::PermissionGranted, 0).open_mic);
    assert!(c.accepts_sound(0));
    let turn = c.turn();
    assert!(c.handle(E::SpeechEnd, 10).submit);
    for e in [
        E::Submitted,
        E::Transcribed,
        E::SpeechQueued,
        E::PlaybackStarted,
    ] {
        let actions = c.handle(e, 20);
        assert!(!actions.close_mic);
        // The indicator stays on while the sound is dropped.
        assert!(c.capture_active() && !c.accepts_sound(20));
    }
    c.handle(E::SpeechStart, 30);
    c.handle(E::SpeechEnd, 40);
    assert_eq!(c.state(), S::Speaking);
    c.handle(E::ReplyDone, 50);
    c.handle(E::PlaybackDone, 1_000);
    assert_eq!(c.state(), S::Listening);
    assert_ne!(c.turn(), turn);
    assert!(!c.accepts_sound(1_000 + TAIL_MS - 1));
    assert!(c.accepts_sound(1_000 + TAIL_MS));
    // Nothing said: the microphone goes off.
    let actions = c.handle(E::Silence, 20_000);
    assert!(actions.close_mic && actions.discard);
    assert_eq!((c.state(), c.hands_free()), (S::Idle, false));
}

#[test]
fn push_to_talk_is_the_default() {
    let (mut c, _) = brought_to(S::Listening);
    assert!(!c.hands_free());
    // Only the button ends it.
    assert_eq!(c.handle(E::SpeechEnd, 1), Actions::default());
    let actions = c.handle(E::TalkReleased, 2);
    assert!(actions.submit && actions.close_mic);
    // Released before permission came: nothing is recorded.
    let (mut c, _) = brought_to(S::RequestingPermission);
    c.handle(E::TalkReleased, 1);
    assert!(!c.handle(E::PermissionGranted, 2).open_mic);
    assert_eq!(c.state(), S::Idle);
}

#[test]
fn hands_free_switched_on_late() {
    // While something is stopped it is not taken.
    let (mut c, _) = brought_to(S::Cancelling);
    c.handle(E::HandsFreeOn, 1);
    c.handle(E::CancelDone, 2);
    assert_eq!((c.state(), c.hands_free()), (S::Idle, false));
    // During a reply, listening follows it.
    let (mut c, _) = brought_to(S::Speaking);
    assert!(c.handle(E::HandsFreeOn, 1).open_mic);
    c.handle(E::ReplyDone, 2);
    c.handle(E::PlaybackDone, 3);
    assert_eq!(c.state(), S::Listening);
    assert!(c.handle(E::HandsFreeOff, 4).close_mic);
}

#[test]
fn talking_over_the_reply() {
    let (mut c, _) = brought_to(S::Speaking);
    let actions = c.handle(E::TalkPressed, 100);
    assert!(actions.stop_playback && actions.stop_work);
    let actions = c.handle(E::CancelDone, 200);
    assert!(actions.open_mic);
    assert_eq!(c.state(), S::Listening);
    assert!(!c.accepts_sound(200) && c.accepts_sound(100 + TAIL_MS));
}

#[test]
fn any_order_keeps_the_promises() {
    let mut random = Random(77);
    let mut c = Conversation::default();
    let mut now = 0;
    let mut mic = false;
    for step in 0..400_000u64 {
        now += random.next() % 2_000;
        let actions = match random.next() % 27 {
            26 => c.tick(now),
            25 => c.handle(E::MicLost, now),
            n => c.handle(EVENTS[n as usize], now),
        };
        mic = (mic || actions.open_mic) && !actions.close_mic;
        assert_eq!(mic, c.capture_active(), "step {step}");
        assert!(!c.accepts_sound(now) || c.capture_active());
        assert!(c.state() != S::Idle || !c.hands_free(), "step {step}");
        if c.state() == S::Speaking {
            assert!(!c.accepts_sound(now));
        }
    }
    c.handle(E::Reset, now);
    assert_eq!(c.state(), S::Idle);
}
