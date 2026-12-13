"""Mock streaming backend. Exercises the harness; measures nothing about inference.

It adds no modeled latency, so its timings are only Python overhead. Its cache is
unbounded and reports *predicted* reuse; observed_cached_tokens stays None.
"""

import hashlib

from .backend import Backend
from .block_identity import Namespace, block_hashes
from .contracts import SCHEMA_VERSION, Capability, CapabilityReport, Usage
from .workload import tokenize


class MockBackend(Backend):
    worker_id = "mock-0"

    def __init__(self, cache_enabled: bool = True, block_size: int = 16, template_revision: str = "mock-0"):
        self.cache_enabled = cache_enabled
        self.block_size = block_size
        self.template_revision = template_revision
        self._seen = set()

    def infer(self, request):
        tokens = tokenize(request.rendered_prompt)
        predicted = 0
        if self.cache_enabled:
            namespace = Namespace(request.model_id, request.model_revision, self.template_revision)
            # The final prompt token is always computed to produce the first output.
            hashes = block_hashes(namespace, tokens[:-1], self.block_size)
            # Chained hashes: a known block implies its whole prefix is known.
            hits = 0
            while hits < len(hashes) and hashes[hits] in self._seen:
                hits += 1
            predicted = hits * self.block_size
            # Also remember a block ending on the final token, for later requests.
            self._seen.update(block_hashes(namespace, tokens, self.block_size))
        digest = hashlib.sha256(request.rendered_prompt.encode()).hexdigest()
        count = min(request.max_output_tokens, 8)
        for i in range(count):
            yield "m" + digest[i * 4 : i * 4 + 4] + " "
        yield Usage(
            prompt_tokens=len(tokens),
            completion_tokens=count,
            finish_reason="stop",
            predicted_cached_tokens=predicted,
        )

    def health(self) -> bool:
        return True

    def capabilities(self):
        evidence = "in-process mock; says nothing about a real engine"
        return CapabilityReport(
            schema_version=SCHEMA_VERSION,
            engine="mock",
            engine_version=None,
            capabilities={
                "streaming": Capability("verified", evidence),
                "prefix_cache_control": Capability("verified", evidence),
                "cache_metrics": Capability("unsupported", "predictions only"),
                "salt_enforcement": Capability("unsupported"),
            },
        )

    def reset_cache(self) -> bool:
        self._seen.clear()
        return True
