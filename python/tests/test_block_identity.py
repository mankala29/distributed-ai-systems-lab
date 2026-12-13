import json
from dataclasses import replace
from pathlib import Path

import pytest

from lab.block_identity import Namespace, block_hashes, matching_blocks
from lab.contracts import InferenceRequest
from lab.mock_backend import MockBackend

FIXTURES = Path(__file__).resolve().parents[2] / "datasets" / "fixtures"
NS = Namespace("m", "1", "1")


def test_matches_block_fixture():
    fixture = json.loads((FIXTURES / "block_cases.json").read_text())
    size = fixture["block_size"]
    for case in fixture["cases"]:
        shared = matching_blocks(block_hashes(NS, case["a"], size), block_hashes(NS, case["b"], size))
        assert shared * size == case["block_aligned_tokens"], case["name"]


def test_change_invalidates_all_later_blocks():
    a = block_hashes(NS, [1, 2, 3, 4, 5, 6], 2)
    b = block_hashes(NS, [1, 2, 9, 4, 5, 6], 2)
    assert a[0] == b[0]
    assert a[1] != b[1]
    assert a[2] != b[2]  # identical tokens, different parent


@pytest.mark.parametrize("field", ["model_id", "model_revision", "template_revision"])
def test_incompatible_namespaces_never_match(field):
    other = replace(NS, **{field: "other"})
    assert matching_blocks(block_hashes(NS, [1, 2], 2), block_hashes(other, [1, 2], 2)) == 0


def test_mock_cache_does_not_cross_templates():
    request = InferenceRequest(**json.loads((FIXTURES / "inference_request.json").read_text()))
    backend = MockBackend(block_size=2)

    def predicted():
        return list(backend.infer(request))[-1].predicted_cached_tokens

    assert predicted() == 0
    assert predicted() > 0
    backend.template_revision = "changed"
    assert predicted() == 0


def test_client_supplied_salt_is_rejected():
    request = json.loads((FIXTURES / "inference_request.json").read_text())
    with pytest.raises(TypeError):
        InferenceRequest(**request, cache_salt="chosen-by-client")
