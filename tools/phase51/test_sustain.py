import unittest
from sustain import policy, readings


class Thermal(unittest.TestCase):
    def test_stops(self):
        for temp, status in [(400, 0), (-1, 0), (350, 3), (350, -1)]:
            with self.assertRaises(RuntimeError):
                policy(temp, status, "performance", False)
        with self.assertRaises(RuntimeError):
            readings("temperature: 320")
        self.assertEqual(readings("  temperature: 329\nThermal Status: 2"), (329, 2))

    def test_limits(self):
        for temp, status, cooling, choice in [
            (354, 0, False, (4, 0)), (355, 0, False, (3, 3)),
            (370, 0, False, (2, 6)), (330, 1, False, (2, 6)),
            (383, 0, False, (0, 10)), (350, 2, False, (0, 10)),
            (366, 0, True, (0, 10)), (365, 0, True, (3, 3)),
        ]:
            self.assertEqual(policy(temp, status, "balanced", cooling), choice)
        self.assertEqual(policy(350, 0, "efficiency", False), (2, 6))
        self.assertEqual(policy(369, 0, "performance", False), (4, 0))


if __name__ == "__main__":
    unittest.main()
