import os
import unittest

import devices
import wire


class Pipe(wire.Worker):
    """A worker that gives back what it gets, a few bytes at a time."""

    def __init__(self):
        self.near, self.far = os.pipe()
        super().__init__("pipe", self.near, self.far)


class Wire(unittest.TestCase):
    def setUp(self):
        self.worker = Pipe()

    def tearDown(self):
        os.close(self.worker.near)
        os.close(self.worker.far)

    def test_every_byte_value_returns_between_log_text(self):
        data = bytes(range(256)) * 3
        os.write(self.worker.far, b"log BMW\n")
        self.assertEqual(self.worker.call(wire.ECHO, data), data)
        self.assertNotIn(b"\x1e", wire.pack(wire.ECHO, data))

    def test_an_escape_cut_in_two(self):
        frame = wire.pack(wire.ECHO, b"\x1d\x1e")
        cut = frame.index(b"\x1d") + 1
        os.write(self.worker.far, frame[:cut])
        with self.assertRaises(wire.Gone):
            self.worker.receive(0.05)
        os.write(self.worker.far, frame[cut:])
        self.assertEqual(self.worker.receive(1), (wire.ECHO, b"\x1d\x1e"))

    def test_damage_and_refusal_are_told(self):
        frame = bytearray(wire.pack(wire.ECHO, b"abc"))
        frame[13] ^= 1
        os.write(self.worker.far, frame)
        with self.assertRaises(wire.Gone):
            self.worker.receive(1)
        os.write(self.worker.far, wire.pack(wire.ERROR, b"too hot"))
        with self.assertRaises(wire.Refused):
            self.worker.receive(1)


class Fake:
    def __init__(self, name, rate, dies=False):
        self.name, self.rate, self.dies = name, rate, dies
        self.again, self.breaks = None, 0

    def close(self):
        pass

    def info(self):
        return {}

    def ask(self, most, question):
        import time
        time.sleep(most / self.rate)
        if self.dies:
            raise wire.Gone(f"{self.name}: unplugged")
        yield question.encode()
        yield {"tokens": most}


class Sharing(unittest.TestCase):
    def test_all_answers_arrive_and_the_fast_one_gives_more(self):
        pool = devices.Pool([Fake("fast", 2000), Fake("slow", 400)], [str(i) for i in range(24)], 20)
        pool.run()
        self.assertEqual([a[1] for a in pool.answers], [str(i) for i in range(24)])
        self.assertGreater(pool.stats["fast"]["questions"], pool.stats["slow"]["questions"])

    def test_a_lost_device_gives_its_question_back(self):
        pool = devices.Pool([Fake("good", 2000), Fake("bad", 1000, dies=True)], ["a", "b", "c"], 20)
        pool.run()
        self.assertEqual([a[:2] for a in pool.answers], [("good", q) for q in "abc"])
        self.assertIn("bad", pool.gone)

    def test_a_device_whose_link_broke_goes_on(self):
        loose = Fake("loose", 1000, dies=True)
        loose.again = lambda: Fake("loose", 1000)
        pool = devices.Pool([loose], ["a", "b"], 20)
        pool.run()
        self.assertEqual([a[:2] for a in pool.answers], [("loose", "a"), ("loose", "b")])
        self.assertFalse(pool.gone)
        self.assertEqual(pool.workers[0].breaks, 1)

    def test_a_slow_device_leaves_the_last_question(self):
        pool = devices.Pool([Fake("fast", 1), Fake("slow", 1)], ["a"], 100)
        pool.rate = {"fast": 100.0, "slow": 10.0}
        self.assertTrue(pool.should_take("fast"))
        self.assertFalse(pool.should_take("slow"))


if __name__ == "__main__":
    unittest.main()
