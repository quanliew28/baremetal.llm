# Using the phone's model from your own programs

The phone answers OpenAI's chat API, so most programs that let you set a "base URL" can use it. What it does and refuses
in detail: [`phase36/OPENAI-API.md`](phase36/OPENAI-API.md).

## Turn it on (USB cable)

1. Start the phone with `bmllm.net=usb` and open `http://192.168.77.1` with the code on its screen.
2. **Settings → Other programs → OpenAI-compatible API**, then **Apply**. The same switch is on the phone's CONFIG screen.
3. **API key → Make a new key**. Copy it: it is shown once.

Programs need the base address `http://192.168.77.1/v1` and that key.

## Try it

```sh
export KEY=bml-...
curl http://192.168.77.1/v1/models -H "Authorization: Bearer $KEY"
curl http://192.168.77.1/v1/chat/completions -H "Authorization: Bearer $KEY" \
  -d '{"model": "MODEL", "messages": [{"role": "user", "content": "Say hello."}]}'
```

`MODEL` is the `id` that the first command shows. Another name is refused.

```python
from openai import OpenAI
client = OpenAI(base_url="http://192.168.77.1/v1", api_key="bml-...")
model = client.models.list().data[0].id
stream = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": "Say hello."}], stream=True)
for part in stream:
    if part.choices:
        print(part.choices[0].delta.content or "", end="")
```

```js
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://192.168.77.1/v1", apiKey: "bml-..." });
const model = (await client.models.list()).data[0].id;
const reply = await client.chat.completions.create({ model, messages: [{ role: "user", content: "Say hello." }] });
console.log(reply.choices[0].message.content);
```

## Keep the key over a restart

The phone stores nothing over a restart. The dialog that shows a new key also shows a start option,
`bmllm.api_key=<64 digits>`. Start the phone with it and the same key works again, with the API on. The option holds a
fingerprint (SHA-256): the key cannot be read from it.

## Over Wi-Fi

1. Make a second key: in the **API key** dialog choose **Wi-Fi**.
2. On the phone: **SYSTEM → Wi-Fi**, join the network, **API for programs over Wi-Fi: turn on**. The address is shown there.

- **It is not encrypted.** Others on that network could read the key and the chats. Use it on a network you trust.
- It is off for every new network and after every restart. `bmllm.api_wifi_key=<64 digits>` keeps the key, not the switch.
- Only `/v1/` is served: no files, no saved chats, no settings, no restart. After five wrong keys more of them are refused
  for a minute; the right key always works.

## What to expect

- **You come first.** A message sent on the phone or its page ends a program's request, which gets 409 `model_in_use`.
- **Heat:** with `bmllm.cpufreq=max` also start with `bmllm.governor=on`. The phone then slows down when it warms up quickly.
  Without it a larger model is stopped instead, and programs get 503 `cooling_down`.
- Requests wait their turn: two may wait, then 429. OpenAI's libraries try again by themselves.
- The chats of programs are not shown on the phone and not saved.
- **Tools** (function calls) need an image built with `--features apps` and a model that can call them, such as
  Qwen3.5-0.8B. The phone never runs a tool: your program does.
