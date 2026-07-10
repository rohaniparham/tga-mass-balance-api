"""In-memory and optional Redis-compatible job storage."""

from __future__ import annotations

import copy
import json
import os
import threading
from abc import ABC, abstractmethod
from typing import Any


class JobStore(ABC):
    @abstractmethod
    def put(self, job_id: str, value: dict[str, Any]) -> None: ...

    @abstractmethod
    def get(self, job_id: str) -> dict[str, Any] | None: ...

    def update(self, job_id: str, **changes: Any) -> dict[str, Any] | None:
        value = self.get(job_id)
        if value is None:
            return None
        value.update(changes)
        self.put(job_id, value)
        return value


class MemoryJobStore(JobStore):
    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.RLock()

    def put(self, job_id: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._jobs[job_id] = copy.deepcopy(value)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            value = self._jobs.get(job_id)
            return copy.deepcopy(value) if value is not None else None

    def update(self, job_id: str, **changes: Any) -> dict[str, Any] | None:
        with self._lock:
            if job_id not in self._jobs:
                return None
            self._jobs[job_id].update(copy.deepcopy(changes))
            return copy.deepcopy(self._jobs[job_id])


class RedisJobStore(JobStore):
    def __init__(self, url: str, ttl_days: int = 14) -> None:
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError("REDIS_URL is set but the optional 'redis' package is not installed.") from exc
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._client.ping()
        self._ttl_seconds = max(1, int(ttl_days)) * 86400

    def _key(self, job_id: str) -> str:
        return f"tga-job:{job_id}"

    def put(self, job_id: str, value: dict[str, Any]) -> None:
        self._client.setex(self._key(job_id), self._ttl_seconds, json.dumps(value, allow_nan=False))

    def get(self, job_id: str) -> dict[str, Any] | None:
        value = self._client.get(self._key(job_id))
        return json.loads(value) if value else None


def create_job_store() -> JobStore:
    redis_url = os.getenv("REDIS_URL")
    if redis_url:
        return RedisJobStore(redis_url, int(os.getenv("JOB_RESULT_TTL_DAYS", "14")))
    return MemoryJobStore()
