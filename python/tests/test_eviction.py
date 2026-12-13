from lab.eviction import build_sequence, summarize
from lab.workload import MockCodec


def test_only_the_reused_condition_touches_the_target():
    idle = build_sequence(MockCodec(), 11, "idle", 3, 64, 32)
    reused = build_sequence(MockCodec(), 11, "reused", 3, 64, 32)
    assert [p for p, _ in idle] == ["prime", "filler", "filler", "filler", "probe"]
    assert [p for p, _ in reused] == ["prime"] + ["touch", "filler"] * 3 + ["probe"]
    assert reused[-1][1][:64] == reused[0][1][:64]


def test_fillers_share_no_first_token():
    steps = build_sequence(MockCodec(), 11, "idle", 4, 64, 32)
    firsts = [tokens[0] for phase, tokens in steps if phase == "filler"]
    assert len(set(firsts)) == 4 and steps[0][1][0] not in firsts


def test_summary_skips_the_warmup_pass():
    base = {"condition": "idle", "fillers": 1, "error": None, "ttft_ms": 10.0,
            "prompt_tokens": 100, "observed_cached_tokens": 64}
    events = [dict(base, repeat=r, phase=p) for r in (-1, 0) for p in ("filler", "probe")]
    row = summarize(events)[0]
    assert (row["trials"], row["unrelated_tokens"], row["median_cached_tokens"]) == (1, 100, 64)
