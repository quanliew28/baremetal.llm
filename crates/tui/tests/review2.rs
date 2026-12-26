//! Review 2: each ignored test shows one finding and fails while it is open.

mod common;

use inference_core::constraint::ByteConstraint;
use inference_core::sampler::SamplerConfig;
use inference_core::{KvType, Model, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{Clock, InlinePool};
use tokenizer::Tokenizer;
use tui::engine::{CoreEngine, Engine, EngineError, EngineStep};

struct Still;
impl Clock for Still {
    fn now_ns(&self) -> u64 {
        0
    }
}

const CONTEXT: usize = 2048;

fn engine(config: SamplerConfig) -> CoreEngine<Still> {
    let bytes: &'static [u8] = common::tiny::tiny_gguf_varied(CONTEXT as u32).leak();
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
    CoreEngine::new(
        model,
        Tokenizer::from_gguf(&gguf).unwrap(),
        &[&backend_scalar::Scalar],
        0,
        &InlinePool,
        SessionOptions {
            kv_type: KvType::F32,
            context_len: CONTEXT,
            max_bytes: 64 << 20,
        },
        config,
        None,
        40,
        Still,
    )
    .unwrap()
}

/// Exactly this text, and then the end.
struct Exactly(Vec<u8>, usize);

impl ByteConstraint for Exactly {
    fn allows(&self, bytes: &[u8]) -> bool {
        self.0[self.1..].starts_with(bytes)
    }
    fn accept(&mut self, bytes: &[u8]) {
        self.1 += bytes.len();
    }
    fn may_end(&self) -> bool {
        self.1 == self.0.len()
    }
    fn must_end(&self) -> bool {
        self.may_end()
    }
}

#[test]
fn an_honest_reply_of_equal_items_is_not_a_repetition() {
    // A list of a hundred zeros, as a tool's argument may be.
    let wanted = format!("[{}0]", "0, ".repeat(99));
    let mut engine = engine(SamplerConfig::GREEDY);
    engine.limit_reply(Some(1000));
    engine.constrain(Some(Box::new(Exactly(wanted.clone().into_bytes(), 0))));
    engine.start("hello", 0).unwrap();
    let mut text = String::new();
    let end = loop {
        match engine.step(0) {
            EngineStep::Token(t) => text.push_str(&t),
            EngineStep::Progress => {}
            EngineStep::Done => break Ok(()),
            EngineStep::Error(e) => break Err::<(), EngineError>(e),
            EngineStep::Idle => panic!("idle"),
        }
    };
    assert_eq!((end, text.len()), (Ok(()), wanted.len()));
}

#[cfg(feature = "apps")]
mod screen {
    use applang::vm::Node;
    use applang::widgets::Widget;
    use applang::Value;
    use platform_api::{FramebufferInfo, InputEvent, Key, PixelFormat, Rect};
    use tui::app::FontChoice;
    use tui::apps::{Action, AppView, TargetKind};
    use tui::render::{Theme, ThemeId};

    fn node(widget: Widget, args: Vec<Value>) -> Node {
        Node {
            widget,
            args,
            children: Vec::new(),
            line: 0,
        }
    }

    /// Taps the field, presses `key` and gives what would be stored.
    fn typed(nodes: &[Node], held: &str, key: Key) -> String {
        let info = FramebufferInfo {
            width: 1080,
            height: 2400,
            stride_bytes: 4320,
            format: PixelFormat::Xrgb8888,
        };
        let area = Rect {
            x: 0,
            y: 0,
            w: 1080,
            h: 2400,
        };
        let theme = Theme::get(ThemeId::PhosphorGreen);
        let mut view = AppView::new(info, area, theme, FontChoice::Auto, Some(395));
        view.show("t", nodes, &|_| Some(Value::text(held)));
        let field = view
            .targets()
            .into_iter()
            .find(|t| t.kind == TargetKind::Input)
            .unwrap();
        view.reveal(field.id);
        let at = view
            .targets()
            .into_iter()
            .find(|t| t.id == field.id)
            .unwrap()
            .visible;
        for (phase, t_ns) in [
            (platform_api::TouchPhase::Down, 1_000_000),
            (platform_api::TouchPhase::Up, 50_000_000),
        ] {
            view.input(InputEvent::Touch {
                slot: 0,
                phase,
                x: at.x + at.w / 2,
                y: at.y + at.h / 2,
                t_ns,
            });
        }
        view.input(InputEvent::Key {
            key,
            pressed: true,
            t_ns: 100_000_000,
        });
        match view.take_actions().pop() {
            Some(Action::Set {
                value: Value::Text(t),
                ..
            }) => t.to_string(),
            None => held.to_string(),
            other => panic!("{other:?}"),
        }
    }

    fn input() -> Node {
        node(Widget::Input, vec![Value::Int(0), Value::None])
    }

    #[test]
    fn deleting_one_character_of_a_long_text_deletes_one() {
        let held = "a".repeat(5000);
        let stored = typed(&[input()], &held, Key::Backspace);
        assert!(
            stored == held || stored == held[1..],
            "{} characters are left, ending {:?}",
            stored.len(),
            &stored[stored.len() - 12..]
        );
    }

    #[test]
    fn texts_above_a_field_do_not_empty_it() {
        // Sixteen long texts use up what one view may show.
        let long = Value::text(&"x".repeat(4096));
        let mut nodes: Vec<Node> = (0..16)
            .map(|_| node(Widget::Text, vec![long.clone(), Value::None, Value::None]))
            .collect();
        nodes.push(input());
        let stored = typed(&nodes, "Alice", Key::Char('!'));
        assert!(stored.starts_with("Alice"), "the name is now {stored:?}");
    }
}
