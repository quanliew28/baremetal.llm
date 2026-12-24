"""Small-sample statistics for the benchmark scripts (standard library only).

The percentile is nearest-rank and the interval is Student's t, as in
crates/benchmark/src/stats.rs. The interval is given from three samples on:
with fewer it says nothing useful.
"""
import math
import statistics as st

# t(0.975, df) for df 1..30; larger df use the df=30 value (slightly wide).
T95 = [12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622, 2.2281,
       2.2010, 2.1788, 2.1604, 2.1448, 2.1314, 2.1199, 2.1098, 2.1009, 2.0930, 2.0860,
       2.0796, 2.0739, 2.0687, 2.0639, 2.0595, 2.0555, 2.0518, 2.0484, 2.0452, 2.0423]
CI_MIN_SAMPLES = 3


def percentile(values, p):
    """Nearest rank: the value at 1-based rank ceil(p * n). None if empty."""
    if not values:
        return None
    s = sorted(values)
    rank = min(max(math.ceil(p * len(s) - 1e-9), 1), len(s))
    return s[rank - 1]


def summarize(values):
    """Dict of n, median, mean, stdev, min, max and the 95 % interval of the
    mean. `None` values (not measured) are left out, never read as zero."""
    v = [float(x) for x in values if x is not None]
    out = dict.fromkeys(("median", "mean", "stdev", "min", "max", "ci95_low", "ci95_high"))
    out["n"] = len(v)
    if not v:
        return out
    out.update(median=st.median(v), mean=sum(v) / len(v), min=min(v), max=max(v))
    if len(v) >= 2:
        out["stdev"] = st.stdev(v)
    if len(v) >= CI_MIN_SAMPLES:
        half = T95[min(len(v) - 1, len(T95)) - 1] * out["stdev"] / math.sqrt(len(v))
        out["ci95_low"], out["ci95_high"] = out["mean"] - half, out["mean"] + half
    return out
