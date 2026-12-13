import json
from pathlib import Path

import pytest

from lab.bench import run, summarize, timed_infer
from lab.contracts import InferenceRequest, Usage
from lab.kv_memory import kv_bytes
from lab.prefix import block_aligned, common_prefix_len
from lab.workload import build_cases, shared_prefix

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "datasets" / "fixtures"
CONFIG = json.loads((ROOT / "configs" / "local" / "poc01_mock.json").read_text())


def test_prefix_matches_shared_fixture():
    fixture = json.loads((FIXTURES / "block_cases.json").read_text())
    for case in fixture["cases"]:
        common = common_prefix_len(case["a"], case["b"])
        assert common == case["common_tokens"], case["name"]
        assert block_aligned(common, fixture["block_size"]) == case["block_aligned_tokens"]


def test_request_fixture_matches_python_contract():
    InferenceRequest(**json.loads((FIXTURES / "inference_request.json").read_text()))


def test_workload_is_deterministic_and_seeded():
    assert build_cases(11) == build_cases(11)
    assert build_cases(11) != build_cases(23)


def test_guide_lengths_are_exact_and_nested():
    short, long = shared_prefix("japan", 512, 11), shared_prefix("japan", 1024, 11)
    assert (len(short), len(long)) == (512, 1024)
    assert long[:512] == short


def test_mutation_and_placement_control_the_common_prefix():
    cases = {c["case_id"]: c for c in build_cases(11)}

    def shared(case_id):
        case = cases[case_id]
        return common_prefix_len(case["priming"][0]["tokens"], case["measured"][0]["tokens"])

    assert shared("C-begin") < shared("C-middle") < shared("C-end")
    assert shared("D-guide_first") >= 1024
    assert shared("D-role_first") < 16
    lengths = {len(cases["C-" + n]["measured"][0]["tokens"])
               for n in ("begin", "middle", "end")}
    assert len(lengths) == 1


def test_timing_uses_first_token_and_records_errors():
    class Fake:
        def __init__(self, fail):
            self.fail = fail

        def infer(self, request):
            yield ""  # an empty chunk is not a token
            if self.fail:
                raise RuntimeError("boom")
            yield "a"
            yield Usage(completion_tokens=1)

    ticks = iter([0, 5_000_000, 9_000_000])
    ok = timed_infer(Fake(False), None, clock=lambda: next(ticks))
    assert (ok["ttft_ms"], ok["end_to_end_ms"], ok["error"]) == (5.0, 9.0, None)
    failed = timed_infer(Fake(True), None)
    assert failed["ttft_ms"] is None
    assert failed["prompt_tokens"] is None
    assert "boom" in failed["error"]


def test_unknown_values_stay_unknown_in_summary():
    event = dict(case_id="x", condition="cache_on", phase="measured", index=0, error=None,
                 output="a", ttft_ms=None, end_to_end_ms=1.0, prompt_tokens=None,
                 reusable_prefix_tokens=0, predicted_cached_tokens=None,
                 observed_cached_tokens=None)
    row = summarize([event])[0]
    assert row["median_ttft_ms"] is None
    assert row["prompt_tokens"] is None
    assert row["observed_cached_tokens"] is None


def test_mock_run_end_to_end(tmp_path):
    out = run(CONFIG, tmp_path)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["mode"] == "mock" and manifest["errors"] == 0
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert all(e["observed_cached_tokens"] is None for e in events)
    assert all(e["predicted_cached_tokens"] == 0 for e in events if e["condition"] == "cache_off")
    assert all(row["output_matches_cache_off"] for row in summarize(events))


def test_kv_memory_formula():
    assert kv_bytes(layers=2, kv_heads=4, head_dim=8, bytes_per_element=2, tokens=10) == 2560
    with pytest.raises(TypeError):
        kv_bytes(layers=2)


def test_vllm_stream_is_parsed(monkeypatch):
    import io

    from lab import vllm_backend

    lines = (b'data: {"choices":[{"text":"","finish_reason":null}]}\n\n'
             b'data: {"choices":[{"text":"hi","finish_reason":"length"}]}\n\n'
             b'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":1,'
             b'"prompt_tokens_details":{"cached_tokens":16}}}\n\n'
             b'data: [DONE]\n\n')
    monkeypatch.setattr(vllm_backend, "_post", lambda *a, **k: io.BytesIO(lines))
    request = InferenceRequest(**json.loads((FIXTURES / "inference_request.json").read_text()))
    items = list(vllm_backend.VllmBackend("http://unused", "m").infer(request))
    assert items[0] == "hi"
    assert (items[-1].prompt_tokens, items[-1].observed_cached_tokens) == (20, 16)
    assert items[-1].predicted_cached_tokens is None

    monkeypatch.setattr(vllm_backend, "_post", lambda *a, **k: io.BytesIO(lines.split(b"data: [DONE]")[0]))
    with pytest.raises(RuntimeError):
        list(vllm_backend.VllmBackend("http://unused", "m").infer(request))
