import numpy as np
from segments import *


def test_merge():
    s = [{"start": 1.0, "end": 3.0}, {"start": 3.2, "end": 5.0}, {"start": 6.0, "end": 7.0}]
    assert merge_segments(s, 0.4) == [{"start": 1.0, "end": 5.0}, {"start": 6.0, "end": 7.0}]


def test_drop_short():
    assert drop_short([{"start": 0, "end": 0.3}, {"start": 1, "end": 2}], 0.5) == [{"start": 1, "end": 2}]


def _sig(dur=60, sr=16000, pause_at=(17.3,), pause_len=0.3):
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.1, int(dur * sr)).astype(np.float32)
    for p in pause_at:
        x[int(p * sr):int((p + pause_len) * sr)] *= 0.001
    return x


def test_split_on_pause():
    x = _sig()
    out = split_long_segments(x, [{"start": 0.0, "end": 60.0}], max_dur=25.0)
    assert abs(out[0]["end"] - 17.45) < 0.2
    assert all(o["end"] - o["start"] <= 25.0 + 1e-6 for o in out)
    assert out[0]["end"] == out[1]["start"] and out[-1]["end"] == 60.0


def test_split_no_loss():
    x = _sig()
    out = split_long_segments(x, [{"start": 0.0, "end": 60.0}])
    assert sum(o["end"] - o["start"] for o in out) == 60.0


def test_pack():
    s = [{"start": 0, "end": 3}, {"start": 3.5, "end": 8}, {"start": 8.5, "end": 21}, {"start": 22, "end": 30}]
    out = pack_segments(s, target_dur=20, max_dur=25, max_gap=1.5)
    assert all(o["end"] - o["start"] <= 25 for o in out)
    assert out[0] == {"start": 0, "end": 21}


def test_pad_no_overlap():
    s = [{"start": 1, "end": 2}, {"start": 2.1, "end": 3}]
    out = pad_segments(s, total=3.05, pad=0.15)
    assert out[0]["end"] <= out[1]["start"] and out[1]["end"] <= 3.05 and out[0]["start"] >= 0.8


def test_slice_roundtrip():
    import io, soundfile as sf
    x = _sig(5)
    b = slice_chunks(x, [{"start": 1, "end": 2}])[0]
    y, sr = sf.read(io.BytesIO(b))
    assert sr == 16000 and len(y) == 16000


def test_batches():
    b = make_batches([10] * 40, max_items=16, max_seconds=240)
    assert sum(len(x) for x in b) == 40 and [i for x in b for i in x] == list(range(40))
    assert all(len(x) <= 16 for x in b)
    b2 = make_batches([100, 100, 100], max_items=16, max_seconds=240)
    assert b2 == [[0, 1], [2]]
