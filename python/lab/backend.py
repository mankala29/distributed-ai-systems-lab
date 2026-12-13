"""Minimal inference backend interface."""

from abc import ABC, abstractmethod
from typing import Iterator, Optional, Union

from .contracts import CapabilityReport, InferenceRequest, Usage


class Backend(ABC):
    worker_id: str

    @abstractmethod
    def infer(self, request: InferenceRequest) -> Iterator[Union[str, Usage]]:
        """Yield output tokens as str, then exactly one final Usage."""

    @abstractmethod
    def health(self) -> bool:
        ...

    @abstractmethod
    def capabilities(self) -> CapabilityReport:
        ...

    def metrics(self) -> Optional[dict]:
        return None

    def reset_cache(self) -> bool:
        """Return False if the engine cannot reset its cache."""
        return False
