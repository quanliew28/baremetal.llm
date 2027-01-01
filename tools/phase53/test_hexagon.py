import unittest
from hexagon import verified


class Evidence(unittest.TestCase):
    def test_require_actual_hvx(self):
        row = dict(requested_backend="dsp", backend="qualcomm-hexagon", kernel="hvx-vrmpy/3",
                   contract="i8", timed_calls=10, numerics=dict(exact=True, checked=8192))
        self.assertTrue(verified(row))
        for change in [dict(backend="cpu"), dict(kernel="scalar"), dict(fallback="cpu"),
                       dict(timed_calls=0), dict(numerics=dict(exact=True, checked=1)),
                       dict(numerics=dict(exact=False, checked=8192))]:
            self.assertFalse(verified({**row, **change}))


if __name__ == "__main__":
    unittest.main()
