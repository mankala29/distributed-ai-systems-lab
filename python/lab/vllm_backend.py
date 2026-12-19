"""Adapter for a local vLLM / vLLM-Metal server, standard library only.

Start the server with scripts/serve_vllm.sh: cached token counts need
--enable-prompt-tokens-details and cache reset needs VLLM_SERVER_DEV_MODE=1.
"""

import json
import urllib.request

from .backend import Backend
from .contracts import SCHEMA_VERSION, Capability, CapabilityReport, Usage


class VllmCodec:
    """Tokenizes with the served model; prompts are sent as token IDs."""

    def __init__(self, base_url: str, model: str):
        self.base_url, self.model = base_url, model
        self.name = "vllm:" + model
        self._cache = {}

    def encode(self, text: str) -> list:
        if text not in self._cache:
            body = {"model": self.model, "prompt": text, "add_special_tokens": False}
            with _post(self.base_url + "/tokenize", body) as response:
                self._cache[text] = json.load(response)["tokens"]
        return list(self._cache[text])

    def render(self, tokens):
        return "", tuple(tokens)

    def markers(self, count: int, avoid) -> list:
        return [i for i in range(1000, 1000 + count + 1) if i != avoid][:count]


def _post(url, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method="POST", headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(request, timeout=timeout)


class VllmBackend(Backend):
    """`cache_enabled=False` asks the runner to reset the cache before every request.

    The server keeps prefix caching configured, so this measures a cold cache,
    not a server running with caching disabled.
    """

    worker_id = "vllm-0"

    def __init__(self, base_url: str, model: str, cache_enabled: bool = True):
        self.base_url, self.model, self.cache_enabled = base_url, model, cache_enabled

    def infer(self, request):
        body = {
            "model": self.model,
            "max_tokens": request.max_output_tokens,
            "temperature": request.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        body["prompt"] = list(request.prompt_token_ids or []) or request.rendered_prompt
        if request.stop:
            body["stop"] = list(request.stop)
        usage, finish, done = {}, None, False
        with _post(self.base_url + "/v1/completions", body, request.deadline_ms / 1000) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                if line.startswith(b"data: [DONE]"):
                    done = True
                    break
                chunk = json.loads(line[6:])
                if "error" in chunk:
                    raise RuntimeError(chunk["error"])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    finish = choice.get("finish_reason") or finish
                    if choice.get("text"):
                        yield choice["text"]  # a text chunk, not necessarily one token
        if not done:
            raise RuntimeError("stream ended early")
        details = usage.get("prompt_tokens_details") or {}
        yield Usage(
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=finish,
            observed_cached_tokens=details.get("cached_tokens"),
        )

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=5) as response:
                return response.status == 200
        except OSError:
            return False

    def version(self) -> str:
        with urllib.request.urlopen(self.base_url + "/version", timeout=5) as response:
            return json.load(response)["version"]

    def capabilities(self):
        evidence = "observed by scripts/smoke_vllm.py on 2026-12-13"
        command = "python3 scripts/smoke_vllm.py"
        verified = Capability("verified", evidence, command)
        return CapabilityReport(
            schema_version=SCHEMA_VERSION,
            engine="vllm-metal",
            engine_version=self.version(),
            capabilities={
                "streaming": verified,
                "cache_metrics": verified,
                "prefix_cache_control": Capability("verified", "reset only; " + evidence, command),
                "salt_enforcement": Capability("unknown"),
                "kv_events": Capability("unknown"),
            },
        )

    def reset_cache(self) -> bool:
        _post(self.base_url + "/reset_prefix_cache").close()  # raises on failure
        return True
