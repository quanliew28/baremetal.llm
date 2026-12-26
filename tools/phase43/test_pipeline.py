import io
import time
from contextlib import nullcontext
from unittest.mock import patch
import pipeline
import struct
from types import SimpleNamespace
import unittest

from pipeline import rewind, shared_prefix, step


def worker(reply):
    return SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(reply))


class Cache(unittest.TestCase):
    @patch("pipeline.TIMEOUT", 0.05)
    def test_timeout(self):
        proc = worker(b"")
        proc.stdout.read = lambda _: time.sleep(2)
        with self.assertRaises(pipeline.TransportError):
            step(proc, 0, b"test")

    @patch("pipeline.stage", side_effect=lambda *args: nullcontext(object()))
    @patch("pipeline.run")
    def test_replay_once(self, run, stage):
        run.side_effect = [([1], {}), BrokenPipeError(), ([2], {})]
        args = SimpleNamespace(last_host=None, verify=False, generate=1, retries=1)
        with patch("builtins.print") as output:
            pipeline.supervise([pipeline.ROOT] * 2, args, [[1], [2]])
        self.assertEqual(stage.call_count, 4)
        self.assertEqual(run.call_args.args[3:5], ([], [2]))
        self.assertEqual(output.call_count, 3)

    def test_prefix(self):
        cached = [1, 5, 7]
        self.assertEqual(shared_prefix(cached, [1, 5, 7, 9]), 3)
        self.assertEqual(shared_prefix(cached, [1, 5, 7]), 2)
        self.assertEqual(shared_prefix(cached, [1, 5]), 1)
        self.assertEqual(shared_prefix(cached, [1, 4, 7]), 1)
        self.assertEqual(shared_prefix(cached, [4]), 0)

    def test_agreement(self):
        ack = struct.pack("<II", 8, 2)
        a, b = worker(ack), worker(ack)
        rewind((a, b), 8, 2)
        self.assertEqual(a.stdin.getvalue(), b.stdin.getvalue())
        self.assertTrue(a.stdin.getvalue().endswith(ack))

    def test_abort_on_stale_or_missing_ack(self):
        for bad in (b"", struct.pack("<II", 7, 2), struct.pack("<II", 8, 3)):
            with self.assertRaises(RuntimeError):
                rewind((worker(struct.pack("<II", 8, 2)), worker(bad)), 8, 2)

    def test_forbid_forward_seek(self):
        with self.assertRaises(RuntimeError):
            rewind([], 1, 2)

    def test_frame_validation(self):
        for pos, size in ((1, 1), (0, 0), (0, 2), (0, 2**31)):
            with self.assertRaises(RuntimeError):
                step(worker(struct.pack("<III", pos, size, 0)), 0, b"test")


if __name__ == "__main__":
    unittest.main()
