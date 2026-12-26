import os
import threading
import unittest
from unittest.mock import patch

from pool import Adaptive, Failure, Peer, Unavailable, infer, load_peers


class Worker:
    def __init__(self, name, action=None, model="demo"):
        self.name = name
        self.model = model
        self.action = action
        self.prompts = []
        self.lock = threading.Lock()

    def supports(self, model, timeout):
        return model == self.model

    def generate(self, model, prompt, tokens, timeout):
        if not self.lock.acquire(blocking=False):
            raise AssertionError("two tasks sent to a single worker")
        try:
            self.prompts.append(prompt)
            if self.action:
                self.action(prompt)
            return prompt.upper(), "stop"
        finally:
            self.lock.release()


class Pool(unittest.TestCase):
    def test_order_and_parallelism(self):
        release = threading.Event()

        def delayed(_):
            self.assertTrue(release.wait(3))

        def faster(prompt):
            if prompt == "third":
                release.set()

        first, second = Worker("a", delayed), Worker("b", faster)
        r = infer([first, second], "demo", ["first", "second", "third"])
        self.assertEqual([v["text"] for v in r["results"]], ["FIRST", "SECOND", "THIRD"])
        self.assertEqual(second.prompts, ["second", "third"])

    def test_quarantine_and_retry(self):
        def busy(_):
            raise Unavailable("HTTP 429")
        slow, good = Worker("hot", busy), Worker("fast")
        result = infer([slow, good], "demo", ["a", "b", "c"])
        self.assertEqual(result["results"][0]["attempts"], ["hot", "fast"])
        self.assertEqual(result["issues"], {"hot": "HTTP 429"})
        self.assertEqual(slow.prompts, ["a"])
        self.assertCountEqual(good.prompts, ["a", "b", "c"])

    def test_no_partial_reduction(self):
        def invalid(_):
            raise Failure("HTTP 400")
        a, b = Worker("a", invalid), Worker("b")
        result = infer([a, b], "demo", ["a", "b"], reduce="combine")
        self.assertEqual(result["reduction"], {"error": "incomplete batch"})
        self.assertEqual(b.prompts, ["b"])

    def test_exact_model_and_exhaustion(self):
        other = Worker("other", model="other")
        result = infer([other], "demo", ["private prompt"])
        self.assertEqual(other.prompts, [])
        self.assertEqual(result["results"][0]["error"], "no eligible peer")

    def test_reducer_gets_ordered_answers(self):
        a, b = Worker("a"), Worker("b")
        result = infer([a, b], "demo", ["foo", "bar"], reduce="summarize")
        self.assertIn('["FOO", "BAR"]', result["reduction"]["text"])

    def test_bounds(self):
        a = Worker("local")
        for prompts in [[], [""], ["x"] * 257, ["ü" * 17000]]:
            with self.assertRaises(Failure):
                infer([a], "demo", prompts)
        self.assertEqual(a.prompts, [])

    @patch.dict(os.environ, {"PHONE_KEY": "not-a-real-key"})
    def test_config(self):
        item = {"name": "one", "url": "http://192.168.77.1", "key_env": "PHONE_KEY"}
        self.assertNotIn("not-a-real-key", repr(load_peers([item])))
        with self.assertRaises(Failure):
            load_peers([item, dict(item, name="two")])
        for url in ["http://example.org", "http://10.0.0.1:0", "http://8.8.8.8",
                    "http://user@192.168.0.1", "http://10.0.0.1/other", "file:///etc/hosts"]:
            with self.assertRaises(Failure):
                load_peers([dict(item, url=url)])

    @patch("pool.http.client.HTTPConnection")
    def test_usb_forward_and_busy_health(self, connection):
        with patch.dict(os.environ, {"KEY": "test-only"}):
            item = {"name": "a", "url": "http://127.0.0.1:8001", "usb_forward": True, "key_env": "KEY"}
            peer = Peer.parse(item)
            with self.assertRaises(Failure):
                Peer.parse(dict(item, url="http://192.168.77.1"))
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.length = 0
        response.read.return_value = b'{"status":"ok","busy":true,"model_loaded":true}'
        with self.assertRaises(Unavailable):
            peer.supports("demo", 3)
        args = connection.return_value.request.call_args.args
        self.assertEqual(args[1], "/health")
        self.assertEqual(args[3]["Host"], "192.168.77.1")
        self.assertNotIn("Authorization", args[3])

    @patch("pool.http.client.HTTPConnection")
    def test_does_not_follow_redirect_or_echo_response(self, connection):
        peer = Peer("local", "127.0.0.1", 1234, "not-a-real-key")
        response = connection.return_value.getresponse.return_value
        response.status = 302
        with self.assertRaisesRegex(Failure, "^HTTP 302$"):
            peer.supports("demo", 5)
        response.read.assert_not_called()
        self.assertEqual(connection.call_count, 1)
        connection.return_value.close.assert_called_once()


class Instrumented(Worker):
    def __init__(self, name, rate, states):
        super().__init__(name)
        self.rate = rate
        self.states = iter(states)

    def supports(self, model, timeout, profile):
        profile.update_health({"heat": next(self.states, "normal"), "cores": 8})
        return True

    def generate(self, model, prompt, tokens, timeout, profile):
        profile.observe(8, 8 / self.rate)
        return super().generate(model, prompt, tokens, timeout)


class Scheduling(unittest.TestCase):
    def batch(self, peers, n=1):
        with patch("sys.stderr"):
            return infer([Adaptive(p) for p in peers], "demo", ["job"] * n)

    def test_newly_warm(self):
        fast = Instrumented("fast", 20, ["normal", "warm"])
        cool = Instrumented("cool", 2, [])
        self.assertEqual(self.batch([fast, cool])["results"][0]["peer"], "cool")

    def test_efficiency_requires_sensor(self):
        peer = Adaptive(Instrumented("test", 1, []), "efficiency")
        for heat in ("warm", "sensor lost", "unknown", "hot"):
            with self.assertRaises(Unavailable):
                peer.update_health({"heat": heat})
        peer.update_health({"heat": "normal"})

    def test_speed(self):
        r = self.batch([Instrumented("a", 2, []), Instrumented("b", 10, [])])
        self.assertEqual(r["results"][0]["peer"], "b")

    def test_thermal_retry_before_prompt(self):
        fast = Instrumented("fast", 20, ["normal", "hot"])
        slow = Instrumented("slow", 1, [])
        r = self.batch([fast, slow])
        self.assertEqual(r["results"][0]["attempts"], ["fast", "slow"])
        self.assertNotIn("job", fast.prompts)

    def test_rediscover_and_warm(self):
        a = Instrumented("a", 20, ["warm"] * 10)
        b = Instrumented("b", 2, ["critical"])
        r = self.batch([a, b], 5)
        self.assertEqual(r["results"][-1]["peer"], "b")
        self.assertFalse(r["issues"])

    def test_no_benchmark_when_hot(self):
        hot = Instrumented("a", 10, ["hot"])
        self.assertIn("error", self.batch([hot])["results"][0])
        self.assertFalse(hot.prompts)


if __name__ == "__main__":
    unittest.main()
