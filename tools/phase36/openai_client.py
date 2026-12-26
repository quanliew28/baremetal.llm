"""Drive the phone's OpenAI-compatible API with the `openai` package, as another program would.

    python3 openai_client.py http://192.168.77.1 --code 123456

The base address is the phone's page, or the same server on this computer (`platform/hosted/examples/api_server.rs`). The access code is used to
make a key on the page (which revokes any earlier one) and to be the phone's user, so a new chat with a few messages is
left among the saved chats. The key is revoked at the end and never printed. Needs `pip install openai`.
"""
import argparse
import sys
import threading
import time

import httpx
import openai

# Words that must never appear in the phone's own chat.
MARK = "Zanzibar"
failures = []


def check(name, good, detail=""):
    print(("PASS " if good else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)
    if not good:
        failures.append(name)


class Page:
    """The person at the phone, through the web page."""

    def __init__(self, base, code):
        self.http = httpx.Client(base_url=base, headers={"X-Code": code}, timeout=60)

    def post(self, path, body=""):
        return self.http.post("/api/" + path, content=body.encode())

    def chat(self):
        return self.http.get("/api/chat?v=0&n=0&h=0").json()

    def idle(self, limit=600):
        end = time.time() + limit
        while time.time() < end:
            state = self.chat()
            if not state["busy"]:
                return state
            time.sleep(0.5)
        raise TimeoutError("the phone's reply did not end")

    def say(self, text):
        r = self.post("send", text)
        r.raise_for_status()
        return r

    def lines(self):
        return [(line["role"], line["text"]) for line in self.idle()["lines"]]


def user(text):
    return {"role": "user", "content": text}


def ask(client, model, messages, **more):
    more.setdefault("temperature", 0)
    more.setdefault("max_tokens", 48)
    return client.chat.completions.create(model=model, messages=messages, **more)


def expect(name, kind, call, code=None, status=None):
    try:
        call()
    except kind as e:
        good = (code is None or e.code == code) and (status is None or e.status_code == status)
        check(name, good, f"{e.status_code} {e.code}")
    except openai.APIError as e:
        check(name, False, f"another error: {type(e).__name__} {e.code}")
    else:
        check(name, False, "it was answered")


def basics(client, base):
    health = httpx.get(base + "/health", timeout=30).json()
    check("health without a key", health.get("model_loaded") is True, str(health))
    wrong = openai.OpenAI(base_url=base + "/v1", api_key="bml-" + "0" * 48, max_retries=0)
    expect("a wrong key", openai.AuthenticationError, wrong.models.list, "invalid_api_key", 401)
    models = [m.id for m in client.models.list()]
    check("model list", len(models) == 1, str(models))
    model = models[0]
    check("one model", client.models.retrieve(model).id == model)
    expect("an unknown model", openai.NotFoundError, lambda: client.models.retrieve("no-such"), "model_not_found")
    return model


def chats(client, model):
    system = {"role": "system", "content": "Answer in one short sentence."}
    r = ask(client, model, [system, user("What colour is a clear sky?")])
    u = r.usage
    check("a chat with a system message", bool(r.choices[0].message.content), r.choices[0].message.content)
    check("usage", u.prompt_tokens > 0 and u.total_tokens == u.prompt_tokens + u.completion_tokens,
          f"{u.prompt_tokens}+{u.completion_tokens}")
    turns = [system, user(f"My cat is called {MARK}."), {"role": "assistant", "content": "A fine name."},
             user("What is my cat called?")]
    r = ask(client, model, turns)
    check("earlier turns reach the model", MARK in r.choices[0].message.content, r.choices[0].message.content)

    question = [user("Count from one to ten in words.")]
    whole = ask(client, model, question).choices[0]
    stream = ask(client, model, question, stream=True, stream_options={"include_usage": True})
    text, reasons, usage, chunks = "", [], None, 0
    for chunk in stream:
        chunks += 1
        usage = chunk.usage or usage
        for c in chunk.choices:
            text += c.delta.content or ""
            reasons += [c.finish_reason] if c.finish_reason else []
    check("a stream says what the whole answer says", text == whole.message.content, f"{chunks} chunks")
    check("a stream ends once, with its reason", reasons == [whole.finish_reason], str(reasons))
    check("a stream's usage", usage is not None and usage.completion_tokens > 0)

    content = whole.message.content
    cut = content[len(content) // 2 : len(content) // 2 + 4]
    r = ask(client, model, question, stop=[cut]).choices[0]
    check("a stop sequence", r.message.content == content[: content.find(cut)] and r.finish_reason == "stop",
          f"stop={cut!r}")
    r = ask(client, model, question, max_tokens=3)
    check("max_tokens", r.choices[0].finish_reason == "length" and r.usage.completion_tokens == 3)
    r = client.completions.create(model=model, prompt="The capital of France is", max_tokens=8, temperature=0)
    check("a plain completion", bool(r.choices[0].text), repr(r.choices[0].text))
    expect("a too long prompt", openai.BadRequestError,
           lambda: ask(client, model, [user("word " * 30000)]), "context_length_exceeded", 400)


def healthy(base, limit=30):
    end = time.time() + limit
    while time.time() < end:
        if httpx.get(base + "/health", timeout=30).json().get("busy") is False:
            return True
        time.sleep(0.2)
    return False


def clients(client, model, base):
    long = [user("Tell a long story about a ship and its crew.")]
    stream = ask(client, model, long, stream=True, max_tokens=4000)
    next(iter(stream))
    stream.close()
    start = time.time()
    check("a client that leaves ends its job", healthy(base), f"{time.time() - start:.1f} s")
    check("and the next request is served", bool(ask(client, model, [user("Say hello.")]).choices[0].message.content))

    questions = [[user("Name a fruit.")], [user("Name a metal.")]]
    alone = [ask(client, model, q).choices[0].message.content for q in questions]
    both = [None, None]

    def run(i):
        try:
            both[i] = ask(client, model, questions[i]).choices[0].message.content
        except openai.APIError as e:
            both[i] = f"error {e.code}"

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    check("two at once are both answered, and share nothing", both == alone, str(both))


def beside_the_user(client, model, page):
    page.post("new").raise_for_status()
    page.say("Name three colours.")
    page.idle()
    before = page.lines()
    time.sleep(16)  # Jobs hold back for a while after the user's turn.
    ask(client, model, [user(f"Say the word {MARK}.")])
    check("an API chat leaves the screen's chat alone", page.lines() == before, f"{len(before)} lines")

    stream = ask(client, model, [user(f"Tell a long story about {MARK}.")], stream=True, max_tokens=4000)
    parts = iter(stream)
    next(parts)
    next(parts)
    page.say("And which is warmest?")
    try:
        for _ in parts:
            pass
        check("the user's message comes first", False, "the stream ran to its end")
    except openai.APIError as e:
        check("the user's message comes first", e.code == "model_in_use", str(e.code))
    expect("and no job while the user's reply is made", openai.ConflictError,
           lambda: ask(client.with_options(max_retries=0), model, [user("Now?")]), "model_in_use", 409)
    page.idle()
    lines = page.lines()
    texts = [t for _, t in lines]
    check("the user's chat went on", "And which is warmest?" in texts and lines[: len(before)] == before,
          f"{len(lines)} lines")
    check("and none of the API's words are in it", not any(MARK in t for t in texts))
    time.sleep(16)
    check("jobs run again afterwards", bool(ask(client, model, [user("Say hello.")]).choices[0].message.content))


def main():
    args = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    args.add_argument("base", help="e.g. http://192.168.77.1")
    args.add_argument("--code", required=True, help="the access code on the phone's screen")
    args = args.parse_args()
    base = args.base.rstrip("/")
    page = Page(base, args.code)
    made = page.post("key", "new")
    if made.status_code != 200:
        sys.exit(f"no key: {made.status_code} {made.text} (is the phone started with bmllm.api=on?)")
    key = made.json()["key"]
    print(f"openai {openai.__version__}, httpx {httpx.__version__}, Python {sys.version.split()[0]}")
    client = openai.OpenAI(base_url=base + "/v1", api_key=key, timeout=600)
    try:
        model = basics(client, base)
        chats(client, model)
        clients(client, model, base)
        beside_the_user(client, model, page)
    finally:
        page.post("key", "revoke")
    expect("a revoked key", openai.AuthenticationError, client.with_options(max_retries=0).models.list, status=401)
    print(f"{len(failures)} failed" + (": " + ", ".join(failures) if failures else ""))
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
