# Going back to a chat without reading it again

VERIFIED ON HOST and, with SmolLM2, ON BARE-METAL DEVICE, 2026-12-25: 47 ms to the first word against 896
([PHONE.md](../phase29/PHONE.md)). That the tokens are the same was compared on the host only.

Opening a saved chat used to make the model read all of it with the next message. Now the engine keeps a copy of a chat's
model state when the user leaves it (`Engine::park_chat`), and puts it back when that chat goes on.

| Model (Mac, one core, 16-bit K/V) | Chat | First word, read again | First word, parked | Putting back |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2 135M Instruct `Q4_0` | 60 tokens | 240 ms | 34 ms | 0.3 ms |
| Qwen3.5 0.8B `Q4_0` | 74 tokens | 1671 ms | 394 ms | 4.4 ms |
| LFM3-Omni 2B `Q4_0` | 60 tokens | 2670 ms | 316 ms | 0.2 ms |

One run each, while other checks ran on the same Mac: the size of the effect, not a benchmark. What is saved grows with the
length of the chat.

## What is kept, and when it is used

- The K/V rows of the chat's tokens, bit for bit, and the recurrent and convolution state where the model has them
  (`crates/inference-core/src/parked.rs`). So the replies are those of a chat that was never left.
- A copy is used only for a chat whose own tokens begin with every token of the copy, in order. A chat never gets the
  state of another one, not even their common beginning.
- Copies live in the engine. They go with it when another model is loaded, so model, tokenizer, K/V type and kernels are
  always the same. Nothing is written to storage.

## Limits

- At most two chats and 256 MiB; the oldest goes first. None is made if the largest free block is less than four times its
  size. The memory shows in the engine's memory figure.
- All copies are dropped when any chat is deleted, before a benchmark, before the context length, cores or kernels
  change, and before a picture, sound or speech is computed. `Clear` keeps none.
- Not for a chat with a picture or sound, which cannot be continued anyway, nor with the history setting that reads the
  template's rendering again.
- Not built: a system prompt shared by all chats (the templates here add none, or a few tokens), and copies that survive
  a restart.

Tests: `crates/tui/tests/parked_chat.rs` (real models, release build), `crates/tui/tests/engine_v2.rs`, and
`a_chat_is_parked_when_left_but_not_when_cleared_or_deleted` in `crates/tui/src/app.rs`.
