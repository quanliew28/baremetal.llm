use alloc::boxed::Box;
use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use crate::channel::Width;
use crate::elements::{self, id};
use crate::frame::{subtype, words};
use crate::rsn::Security;
use crate::sim::*;
use crate::station::{Action, Input, KeyKind, Reason};
use crate::{Channel, Mac};

fn wpa3(h2e: bool, token: bool) -> Setup {
    Setup {
        security: Security::Wpa3,
        h2e,
        token,
        ..Setup::default()
    }
}

fn joined(setup: Setup) -> World {
    let password = (setup.security != Security::Open).then_some(PASSWORD);
    let mut w = World::new(setup);
    w.connect(password);
    w.run(3_000);
    assert!(w.station.is_up(), "{:?}", w.downs());
    assert!(w.downs().is_empty(), "{:?}", w.downs());
    w
}

fn count(w: &World, kind: KeyKind) -> usize {
    w.installs().iter().filter(|(k, _)| *k == kind).count()
}

fn check_keys(w: &World) {
    let pmf = w.ap.pmf_in_use();
    assert!(w.ap.done());
    assert_eq!(count(w, KeyKind::Pairwise), 1);
    assert_eq!(count(w, KeyKind::Group), 1);
    assert_eq!(count(w, KeyKind::Integrity), usize::from(pmf));
    assert!(w.installs().contains(&(KeyKind::Pairwise, w.ap.tk())));
    assert!(w.installs().contains(&(KeyKind::Group, w.ap.gtk)));
}

#[test]
fn every_way_of_joining() {
    let cases = [
        Setup::default(),
        Setup {
            pmf: true,
            ..Setup::default()
        },
        Setup {
            pmf: true,
            psk_sha256: true,
            ..Setup::default()
        },
        Setup {
            mhz: 2437,
            ..Setup::default()
        },
        wpa3(false, false),
        wpa3(true, false),
        wpa3(false, true),
        wpa3(true, true),
        Setup {
            security: Security::Wpa2Wpa3,
            ..Setup::default()
        },
    ];
    for setup in cases {
        check_keys(&joined(setup));
    }
}

#[test]
fn an_open_network_without_a_password() {
    let w = joined(Setup {
        security: Security::Open,
        ..Setup::default()
    });
    assert!(w.installs().is_empty());
}

#[test]
fn what_is_done_and_in_which_order() {
    let w = joined(Setup::default());
    let start = w.log.iter().find_map(|a| match a {
        Action::Start {
            channel, max_dbm, ..
        } => Some((*channel, *max_dbm)),
        _ => None,
    });
    let (channel, dbm) = start.unwrap();
    assert_eq!((channel.width, channel.center_mhz), (Width::Mhz80, 5210));
    // The country element of the network allows less than the list.
    assert_eq!(dbm, 17);
    let at = |f: &dyn Fn(&Action) -> bool| w.log.iter().rposition(f).unwrap();
    let m4 = at(&|a| matches!(a, Action::SendEapol(_)));
    let key = at(&|a| {
        matches!(
            a,
            Action::InstallKey {
                kind: KeyKind::Pairwise,
                ..
            }
        )
    });
    let up = at(&|a| matches!(a, Action::Up));
    assert!(m4 < key && key < up);
}

#[test]
fn debug_shows_no_frame_name_address_or_key() {
    let w = joined(Setup::default());
    let beacon = w.ap.beacon_ies();
    let input = Input::Frame {
        bytes: &beacon,
        mhz: 5180,
        dbm: -50,
        decrypted: false,
    };
    let connect = Input::Connect {
        ssid: crate::Ssid::new(NAME).unwrap(),
        password: crate::Password::new(PASSWORD).ok(),
        shown: Security::Wpa2,
    };
    let text = format!(
        "{:?} {:?} {input:?} {connect:?} {:?}",
        w.log,
        w.station,
        w.station.networks()
    );
    // "home" and the password as text or as numbers, an address, a key.
    for secret in [
        "home",
        "104, 111, 109, 101",
        "correct",
        "99, 111, 114",
        "170, 0, 0",
    ] {
        assert!(!text.contains(secret), "{secret}");
    }
    assert!(!text.contains(&format!("{:?}", w.ap.tk())[1..20]));
}

#[test]
fn a_wrong_password_is_named_and_not_tried_forever() {
    for setup in [Setup::default(), wpa3(false, false), wpa3(true, false)] {
        let mut w = World::new(setup);
        w.connect(Some(b"wrong password"));
        w.run(120_000);
        assert!(!w.station.is_up());
        assert_eq!(w.downs(), vec![Reason::WrongPassword; 3]);
        assert!(w.installs().is_empty());
    }
}

#[test]
fn reasons_a_person_can_be_told() {
    let cases = [
        (
            Security::Enterprise,
            Some(PASSWORD),
            Reason::Unsupported(Security::Enterprise),
        ),
        (
            Security::Weak,
            Some(PASSWORD),
            Reason::Unsupported(Security::Weak),
        ),
        (Security::Wpa2, None, Reason::PasswordNeeded),
        (Security::Open, Some(PASSWORD), Reason::NotProtected),
    ];
    for (security, password, want) in cases {
        let mut w = World::new(Setup {
            security,
            ..Setup::default()
        });
        w.connect(password);
        w.run(60_000);
        assert_eq!(w.downs(), [want]);
        assert_eq!(w.frames_sent(), 0);
    }
    let mut w = World::new(Setup {
        dbm: -92,
        ..Setup::default()
    });
    w.connect(Some(PASSWORD));
    w.run(500);
    assert_eq!(w.downs()[0], Reason::TooFar);
    assert_eq!(w.frames_sent(), 0);
}

#[test]
fn a_network_that_is_not_there_is_looked_for_with_growing_pauses() {
    let mut w = World::new(Setup::default());
    w.audible = false;
    w.connect(Some(PASSWORD));
    w.run(100_000);
    let scans = w
        .log
        .iter()
        .filter(|a| matches!(a, Action::Scan { .. }))
        .count();
    assert!((4..=10).contains(&scans), "{scans}");
    assert!(w.downs().iter().all(|r| *r == Reason::NotFound));
    w.audible = true;
    w.run(40_000);
    assert!(w.station.is_up());
}

#[test]
fn without_a_country_nothing_is_sent() {
    let mut w = World::new(Setup::default());
    w.input(Input::Country {
        code: None,
        channels: &channels(),
    });
    w.connect(Some(PASSWORD));
    assert_eq!(w.downs(), [Reason::NoCountry]);
    w.log.clear();
    w.input(Input::Scan);
    w.run(20_000);
    for action in &w.log {
        if let Action::Scan { channels, .. } = action {
            assert!(channels.iter().all(|c| !c.active));
            assert!(channels.iter().all(|c| c.mhz != 5260 && c.mhz != 5280));
        }
    }
    assert_eq!(w.frames_sent(), 0);
    assert_eq!(w.station.networks().len(), 1);
}

#[test]
fn a_country_taken_away_between_attempts_stops_the_sending() {
    let mut w = World::new(Setup::default());
    w.audible = false;
    w.connect(Some(PASSWORD));
    w.run(500);
    w.input(Input::Country {
        code: None,
        channels: &channels(),
    });
    w.audible = true;
    w.run(60_000);
    assert_eq!(w.frames_sent(), 0);
    assert_eq!(w.downs().last(), Some(&Reason::NoCountry));
}

#[test]
fn the_least_power_of_the_block_holds_and_can_be_lowered() {
    let mut list = channels();
    list.iter_mut().find(|c| c.mhz == 5240).unwrap().max_dbm = 11;
    let mut w = World::new(Setup::default());
    w.input(Input::Country {
        code: Some(*b"DE"),
        channels: &list,
    });
    w.connect(Some(PASSWORD));
    w.run(3_000);
    assert!(w
        .log
        .iter()
        .any(|a| matches!(a, Action::Start { max_dbm: 11, .. })));
    list.iter_mut().for_each(|c| c.max_dbm = 8);
    w.input(Input::Country {
        code: Some(*b"DE"),
        channels: &list,
    });
    assert!(w
        .log
        .iter()
        .any(|a| matches!(a, Action::SetChannel { max_dbm: 8, .. })));
}

#[test]
fn a_forged_confirm_or_endless_tokens_do_not_end_or_prolong_sae() {
    let mut w = World::new(wpa3(false, false));
    w.ap.silent = true;
    w.connect(Some(PASSWORD));
    w.settle();
    // Tokens without end: a few are taken, then the clock decides.
    for i in 0..40u8 {
        let mut body = words(&[3, 1, 76, 19]);
        body.push(i);
        let ask = w.ap.frame_to(STA, subtype::AUTH, &body, false);
        w.send(ask);
        w.settle();
    }
    let commits = w
        .log
        .iter()
        .filter(|a| matches!(a, Action::SendFrame { .. }));
    assert_eq!(commits.count(), 4);
    w.run(10_000);
    assert_eq!(w.downs()[0], Reason::NoAnswer);

    let mut w = World::new(wpa3(false, false));
    w.connect(Some(PASSWORD));
    while !w
        .from_ap
        .iter()
        .any(|a| matches!(a, Air::Frame { bytes, .. } if bytes[0] == 0xb0))
    {
        w.step();
    }
    let mut body = words(&[3, 2, 0, 1]);
    body.extend([9; 32]);
    let forged = w.ap.frame_to(STA, subtype::AUTH, &body, false);
    w.send(forged);
    w.run(3_000);
    assert!(w.station.is_up() && w.downs().is_empty(), "{:?}", w.downs());
}

#[test]
fn radar_and_unlisted_channels_are_never_used() {
    for mhz in [5260, 5500] {
        let mut w = World::new(Setup {
            mhz,
            ..Setup::default()
        });
        w.connect(Some(PASSWORD));
        w.run(10_000);
        assert_eq!(w.frames_sent(), 0);
        assert!(w.downs().iter().all(|r| *r == Reason::NotFound));
    }
}

#[test]
fn a_country_that_takes_the_channel_away_ends_the_link_silently() {
    let mut w = joined(Setup::default());
    let sent = w.frames_sent();
    let only: Vec<Channel> = channels().into_iter().filter(|c| c.mhz < 3000).collect();
    w.input(Input::Country {
        code: Some(*b"US"),
        channels: &only,
    });
    assert_eq!(w.downs(), [Reason::ForbiddenChannel]);
    assert_eq!(w.frames_sent(), sent);
}

#[test]
fn any_one_frame_may_be_lost() {
    for setup in [Setup::default(), wpa3(true, false)] {
        for lost in 0..14 {
            let mut w = World::new(setup.clone());
            w.fate = Box::new(move |n| if n == lost { Fate::Lost } else { Fate::Arrives });
            w.connect(Some(PASSWORD));
            w.run(40_000);
            assert!(w.station.is_up(), "lost {lost}: {:?}", w.downs());
            assert_eq!(count(&w, KeyKind::Pairwise), 1, "lost {lost}");
            assert!(w.installs().contains(&(KeyKind::Pairwise, w.ap.tk())));
        }
    }
}

#[test]
fn every_frame_may_come_twice() {
    for setup in [Setup::default(), wpa3(false, true), wpa3(true, false)] {
        let mut w = World::new(setup);
        w.fate = Box::new(|_| Fate::Twice);
        w.connect(Some(PASSWORD));
        w.run(10_000);
        assert!(w.station.is_up(), "{:?}", w.downs());
        assert_eq!(count(&w, KeyKind::Pairwise), 1);
        assert_eq!(count(&w, KeyKind::Group), 1);
    }
}

#[test]
fn keys_are_not_installed_twice() {
    let mut w = joined(Setup {
        pmf: true,
        ..Setup::default()
    });
    let installs = w.installs().len();
    // Message 3 again, newly signed: answered, not installed.
    let sent = w.frames_sent();
    let m3 = w.ap.message_3();
    w.send(m3.clone());
    w.settle();
    assert_eq!(w.frames_sent(), sent + 1);
    assert_eq!(w.installs().len(), installs);
    // And the very same frame again: nothing at all.
    w.send(m3);
    w.settle();
    assert_eq!(w.frames_sent(), sent + 1);
    let same = w.ap.group_message(false);
    w.send(same);
    w.settle();
    assert_eq!((w.frames_sent(), w.installs().len()), (sent + 2, installs));
}

#[test]
fn group_and_pairwise_keys_are_renewed() {
    let mut w = joined(Setup {
        pmf: true,
        ..Setup::default()
    });
    let group = w.ap.group_message(true);
    w.send(group.clone());
    w.settle();
    assert_eq!(count(&w, KeyKind::Group), 2);
    assert_eq!(count(&w, KeyKind::Integrity), 2);
    w.send(group);
    w.settle();
    assert_eq!(count(&w, KeyKind::Group), 2);
    let old = w.ap.tk();
    let m1 = w.ap.rekey();
    w.send(m1);
    w.settle();
    assert_ne!(w.ap.tk(), old);
    assert_eq!(count(&w, KeyKind::Pairwise), 2);
    assert!(w.installs().contains(&(KeyKind::Pairwise, w.ap.tk())));
    assert!(w.ap.done() && w.station.is_up());
    assert_eq!(w.log.iter().filter(|a| matches!(a, Action::Up)).count(), 1);
}

#[test]
fn a_forged_message_1_does_not_stop_the_handshake() {
    let mut w = World::new(Setup::default());
    w.connect(Some(PASSWORD));
    // Until the station has answered message 1.
    while !w.log.iter().any(|a| matches!(a, Action::SendEapol(_))) {
        w.step();
    }
    let mut forged = w
        .from_ap
        .iter()
        .find_map(|a| match a {
            Air::Eapol(b) => Some(b.clone()),
            _ => None,
        })
        .unwrap();
    // A higher counter and another nonce.
    forged[16] = 200;
    forged[20] ^= 0xff;
    w.send(Air::Eapol(forged));
    w.run(3_000);
    assert!(w.station.is_up() && w.downs().is_empty(), "{:?}", w.downs());
    check_keys(&w);
}

#[test]
fn a_changed_security_element_is_a_downgrade() {
    let mut w = World::new(Setup {
        lie_in_m3: true,
        ..Setup::default()
    });
    w.connect(Some(PASSWORD));
    w.run(500);
    assert_eq!(w.downs()[0], Reason::Downgrade);
    assert!(w.installs().is_empty());
}

#[test]
fn a_wpa3_network_is_not_later_joined_as_wpa2() {
    let mut w = joined(Setup {
        security: Security::Wpa2Wpa3,
        ..Setup::default()
    });
    w.ap.setup.security = Security::Wpa2;
    let out = w.ap.frame_to(STA, subtype::DEAUTH, &words(&[3]), true);
    w.send(out);
    w.run(10_000);
    assert!(!w.station.is_up());
    assert!(w.downs().contains(&Reason::Downgrade));
}

#[test]
fn with_protection_a_forged_deauthentication_is_ignored() {
    let mut w = joined(wpa3(true, false));
    for to in [STA, Mac::BROADCAST] {
        for kind in [subtype::DEAUTH, subtype::DISASSOC] {
            let forged = w.ap.frame_to(to, kind, &words(&[3]), false);
            w.send(forged);
        }
    }
    w.settle();
    assert!(w.station.is_up() && w.downs().is_empty());
    assert_eq!(w.ap.sa_queries, 0);
    // "I do not know you" is asked about, and the answer keeps the link.
    let forged = w.ap.frame_to(STA, subtype::DEAUTH, &words(&[7]), false);
    w.send(forged.clone());
    w.send(forged);
    w.run(5_000);
    assert_eq!(w.ap.sa_queries, 1);
    assert!(w.station.is_up() && w.downs().is_empty());
    // With no answer it was true.
    w.run(10_000);
    w.ap.answers_queries = false;
    let lost = w.ap.frame_to(STA, subtype::DEAUTH, &words(&[6]), false);
    w.send(lost);
    w.run(2_500);
    assert_eq!(w.downs(), [Reason::SentAway(6)]);
}

#[test]
fn a_protected_or_signed_deauthentication_is_obeyed_once() {
    let mut w = joined(wpa3(false, false));
    let real = w.ap.frame_to(STA, subtype::DEAUTH, &words(&[3]), true);
    w.send(real);
    w.settle();
    assert_eq!(w.downs(), [Reason::SentAway(3)]);
    w.run(5_000);
    assert!(w.station.is_up(), "reconnects");

    w.log.clear();
    let signed = w.ap.deauth_signed();
    let mut wrong = signed.clone();
    if let Air::Frame { bytes, .. } = &mut wrong {
        bytes[24] ^= 1;
    }
    w.send(wrong);
    w.settle();
    assert!(w.station.is_up());
    w.send(signed.clone());
    w.settle();
    assert_eq!(w.downs(), [Reason::SentAway(3)]);
    w.run(5_000);
    assert!(w.station.is_up());
    // Replayed into the new link, where the packet number is old.
    w.log.clear();
    w.send(signed);
    w.settle();
    assert!(w.station.is_up() && w.downs().is_empty());
}

#[test]
fn a_query_from_the_access_point_is_answered() {
    let mut w = joined(wpa3(false, false));
    let ask = w.ap.frame_to(STA, subtype::ACTION, &[8, 0, 7, 9], true);
    w.send(ask);
    w.settle();
    assert!(w.log.iter().any(|a| matches!(a,
        Action::SendFrame { bytes, protect: true } if bytes[24..] == [8, 1, 7, 9])));
}

#[test]
fn block_acknowledgements() {
    let mut w = joined(Setup::default());
    // TID 5, 256 frames, from number 100.
    let params: u16 = 2 | (5 << 2) | (256 << 6);
    let mut add = vec![3, 0, 33];
    add.extend(words(&[params, 0, 100 << 4]));
    let add = w.ap.frame_to(STA, subtype::ACTION, &add, false);
    w.send(add);
    let mut delete = vec![3, 2];
    delete.extend(words(&[0x800 | (5 << 12), 1]));
    let delete = w.ap.frame_to(STA, subtype::ACTION, &delete, false);
    w.send(delete);
    w.settle();
    let acks: Vec<_> = w
        .log
        .iter()
        .filter_map(|a| match a {
            Action::BlockAck { tid, start } => Some((*tid, *start)),
            _ => None,
        })
        .collect();
    assert_eq!(acks, [(5, Some((100, 64))), (5, None)]);
}

#[test]
fn beacons_that_stop_end_the_link_and_it_comes_back() {
    let mut w = joined(Setup::default());
    w.audible = false;
    w.ap.silent = true;
    w.run(6_000);
    assert_eq!(w.downs().first(), Some(&Reason::BeaconLost));
    w.audible = true;
    w.ap.silent = false;
    w.run(40_000);
    assert!(w.station.is_up());
}

#[test]
fn a_probe_answer_keeps_the_link() {
    let mut w = joined(Setup::default());
    w.audible = false;
    w.run(20_000);
    assert!(w.station.is_up() && w.downs().is_empty());
    assert!(w.ap.heard.contains(&subtype::PROBE_REQUEST));
}

#[test]
fn channel_switches() {
    let mut csa = Vec::new();
    elements::put(&mut csa, id::CHANNEL_SWITCH, &[1, 48, 3]);
    let mut w = joined(Setup::default());
    let beacon = w.ap.beacon_with(&csa);
    w.send(beacon);
    w.settle();
    assert!(!w.log.iter().any(|a| matches!(a, Action::SetChannel { .. })));
    w.ap.setup.mhz = 5240;
    w.run(1_000);
    let moved = w
        .log
        .iter()
        .any(|a| matches!(a, Action::SetChannel { channel, .. } if channel.primary_mhz == 5240));
    assert!(moved && w.station.is_up());

    let mut radar = Vec::new();
    elements::put(&mut radar, id::CHANNEL_SWITCH, &[1, 52, 3]);
    let beacon = w.ap.beacon_with(&radar);
    w.send(beacon);
    w.settle();
    assert_eq!(w.downs(), [Reason::ForbiddenChannel]);
}

#[test]
fn leaving_says_goodbye_and_stays_left() {
    let mut w = joined(wpa3(false, false));
    w.input(Input::Disconnect);
    w.run(60_000);
    assert_eq!(w.downs(), [Reason::Left]);
    assert!(!w.station.is_up());
    assert!(matches!(
        w.log
            .iter()
            .rfind(|a| matches!(a, Action::SendFrame { .. })),
        Some(Action::SendFrame { protect: true, .. })
    ));
}

/// Every frame the access point sends in a join, cut at every length, given to
/// the station at every stage of another join.
#[test]
fn cut_and_changed_frames_do_no_harm() {
    for setup in [
        wpa3(true, true),
        wpa3(false, true),
        Setup {
            pmf: true,
            ..Setup::default()
        },
    ] {
        let mut recorded = joined(setup.clone());
        let group = recorded.ap.group_message(true);
        recorded.send(group);
        let signed = recorded.ap.deauth_signed();
        recorded.send(signed);
        let frames = recorded.from_ap.clone();
        for stage in 0..10 {
            let mut w = World::new(setup.clone());
            w.fate = Box::new(move |n| {
                if n >= stage {
                    Fate::Lost
                } else {
                    Fate::Arrives
                }
            });
            w.connect(Some(PASSWORD));
            w.settle();
            for air in &frames {
                let whole = match air {
                    Air::Frame { bytes, .. } => bytes.clone(),
                    Air::Eapol(bytes) => bytes.clone(),
                };
                for cut in 0..whole.len() {
                    let mut changed = whole.clone();
                    changed[cut] ^= 0x55;
                    for bytes in [&whole[..cut], &changed[..]] {
                        let input = match air {
                            Air::Frame { decrypted, .. } => Input::Frame {
                                bytes,
                                mhz: 5180,
                                dbm: -50,
                                decrypted: *decrypted,
                            },
                            Air::Eapol(_) => Input::Eapol { from: AP, bytes },
                        };
                        w.station.handle(input, w.now);
                    }
                }
            }
        }
    }
}

#[test]
fn hostile_elements_and_many_networks() {
    let mut w = World::new(Setup::default());
    let mut seed = crate::testutil::random(5);
    for i in 0..2_000u32 {
        let mut body = vec![0u8; 12];
        body[10] = 0x11;
        let mut junk = [0; 64];
        seed(&mut junk);
        let kind = [0, 1, 3, 7, 32, 37, 45, 48, 61, 192, 221, 244, 255][i as usize % 13];
        elements::put(&mut body, id::SSID, b"x");
        elements::put(&mut body, kind, &junk[..usize::from(junk[0]) % 64]);
        let from = Mac([2, 0, 0, 0, (i >> 8) as u8, i as u8]);
        let bytes = crate::frame::build(subtype::BEACON, Mac::BROADCAST, from, from, &body);
        w.input(Input::Frame {
            bytes: &bytes,
            mhz: 2412,
            dbm: -60,
            decrypted: false,
        });
    }
    assert!(w.station.networks().len() <= crate::networks::MOST_NETWORKS);
}

#[test]
fn forged_sae_commits_after_the_keys_neither_panic_nor_prolong() {
    let mut w = World::new(wpa3(false, false));
    w.connect(Some(PASSWORD));
    // Up to the access point's commit, then its confirm is never answered.
    while !w
        .from_ap
        .iter()
        .any(|a| matches!(a, Air::Frame { bytes, .. } if bytes[0] == 0xb0))
    {
        w.step();
    }
    w.ap.silent = true;
    w.settle();
    for _ in 0..300 {
        let forged = w.ap.frame_to(STA, subtype::AUTH, &words(&[3, 1, 0]), false);
        w.send(forged);
        w.settle();
    }
    assert!(w.frames_sent() < 20, "{}", w.frames_sent());

    // Its real commit, again and again: the tries and the clock still end it.
    let mut w = World::new(wpa3(false, false));
    w.connect(Some(PASSWORD));
    let commit = loop {
        let found = w
            .from_ap
            .iter()
            .find(|a| matches!(a, Air::Frame { bytes, .. } if bytes[0] == 0xb0));
        if let Some(found) = found {
            break found.clone();
        }
        w.step();
    };
    w.ap.silent = true;
    w.settle();
    for _ in 0..300 {
        w.send(commit.clone());
        w.settle();
        w.run(100);
    }
    assert!(
        w.downs().contains(&Reason::WrongPassword),
        "{:?}",
        w.downs()
    );
}

/// Joins a network that offers `setup`, chosen as `shown`.
fn chosen(setup: Setup, shown: Security) -> World {
    let mut w = World::new(setup);
    w.input(Input::Connect {
        ssid: crate::Ssid::new(NAME).unwrap(),
        password: crate::Password::new(PASSWORD).ok(),
        shown,
    });
    w.run(5_000);
    w
}

#[test]
fn a_network_shown_as_wpa3_is_never_joined_with_less() {
    let w = chosen(Setup::default(), Security::Wpa3);
    assert_eq!(w.downs()[0], Reason::Downgrade);
    assert_eq!(w.frames_sent(), 0);
    assert!(chosen(wpa3(false, false), Security::Wpa3).station.is_up());
}

#[test]
fn a_louder_wpa2_copy_of_a_mixed_network_is_passed_over() {
    let mut w = World::new(Setup {
        security: Security::Wpa2Wpa3,
        ..Setup::default()
    });
    let real = w.ap.beacon();
    let mut copy = AccessPoint::new(Setup::default()).beacon();
    let Air::Frame { bytes, .. } = &mut copy else {
        unreachable!()
    };
    // Another access point's address, in both places.
    bytes[15] ^= 1;
    bytes[21] ^= 1;
    w.audible = false;
    // The scan is reported over only once the run begins.
    w.connect(Some(PASSWORD));
    for (air, dbm) in [(&real, -70), (&copy, -30)] {
        let Air::Frame { bytes, .. } = air else {
            unreachable!()
        };
        w.input(Input::Frame {
            bytes,
            mhz: 5180,
            dbm,
            decrypted: false,
        });
    }
    w.run(5_000);
    assert!(w.station.is_up(), "{:?}", w.downs());
    assert_eq!(w.station.sae_names().len(), 1);
}

#[test]
fn a_channel_that_turns_listen_only_is_left() {
    let mut w = joined(Setup::default());
    let mut list = channels();
    list.iter_mut()
        .filter(|c| c.mhz == 5180)
        .for_each(|c| c.passive = true);
    let sent = w.frames_sent();
    w.input(Input::Country {
        code: Some(*b"DE"),
        channels: &list,
    });
    assert_eq!(w.downs(), [Reason::ForbiddenChannel]);
    assert_eq!(w.frames_sent(), sent);
}

/// A beacon that announces a move to channel 40 at once.
fn told_to_move(w: &mut World) {
    let mut more = Vec::new();
    elements::put(&mut more, id::CHANNEL_SWITCH, &[0, 40, 0]);
    let beacon = w.ap.beacon_with(&more);
    w.send(beacon);
}

#[test]
fn a_move_nobody_answers_for_ends_a_protected_link() {
    for answers in [true, false] {
        let mut w = joined(wpa3(true, false));
        w.ap.answers_queries = answers;
        told_to_move(&mut w);
        w.run(3_000);
        assert!(w.log.iter().any(|a| matches!(a, Action::SetChannel { .. })));
        assert!(w.ap.sa_queries > 0);
        // Afterwards it joins anew, as after any lost link.
        let lost = w.downs().contains(&Reason::BeaconLost);
        assert_eq!(lost, !answers, "{:?}", w.downs());
    }
}

#[test]
fn a_slow_scan_is_waited_for() {
    let mut w = World::new(Setup::default());
    w.connect(Some(PASSWORD));
    // The radio takes its whole limit before it reports the scan over.
    w.now = 30_000;
    w.input(Input::Tick);
    assert_eq!(w.frames_sent(), 0);
    assert!(w.downs().is_empty(), "{:?}", w.downs());
}
