"""Versioned contracts shared by all five POCs. None means unknown, never zero.

Dataclasses reject unknown fields but do not check types.
WorkflowState and TraceRecord arrive with POC 02.
"""

from dataclasses import dataclass
from typing import Dict, Optional

SCHEMA_VERSION = "0.1"
RUN_MODES = ("mock", "simulation", "metal", "cuda")
CAPABILITY_STATUSES = ("verified", "unsupported", "unknown", "blocked")


@dataclass(frozen=True)
class InferenceRequest:
    schema_version: str
    request_id: str
    tenant_id: str  # trusted internal identity; salts are server-owned
    session_id: str
    model_id: str
    model_revision: str
    guide_id: str
    guide_version: str
    agent_role: str
    rendered_prompt: str
    max_output_tokens: int
    temperature: float
    deadline_ms: int
    # When set, the engine receives these IDs instead of rendered_prompt.
    prompt_token_ids: Optional[tuple] = None
    # Text that ends the reply when generated, for example a newline for one chat line.
    stop: Optional[tuple] = None


@dataclass(frozen=True)
class Usage:
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    observed_cached_tokens: Optional[int] = None
    predicted_cached_tokens: Optional[int] = None


@dataclass(frozen=True)
class InferenceResult:
    schema_version: str
    request_id: str
    worker_id: str
    output: str
    ttft_ms: Optional[float] = None
    end_to_end_ms: Optional[float] = None
    usage: Usage = Usage()
    error: Optional[str] = None


@dataclass(frozen=True)
class Capability:
    status: str
    evidence: Optional[str] = None
    test_command: Optional[str] = None

    def __post_init__(self):
        if self.status not in CAPABILITY_STATUSES:
            raise ValueError("unknown capability status: " + self.status)


@dataclass(frozen=True)
class CapabilityReport:
    schema_version: str
    engine: str
    engine_version: Optional[str]
    capabilities: Dict[str, Capability]
