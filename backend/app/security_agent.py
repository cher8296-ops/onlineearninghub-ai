"""Small, dependency-free defensive request-monitoring agent.

This agent is deliberately conservative: it detects common automated web probes
in URL metadata only, never reads user prompts or upload contents, and applies
short in-memory containment to repeat suspicious sources. It is not a WAF or
a substitute for managed edge protection, patching, backups, or human response.
"""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from urllib.parse import unquote

from starlette.responses import JSONResponse


PROBE_PATHS = (
    re.compile(r"(^|/)(\.env(?:\.|$)|\.git(?:/|$)|wp-admin(?:/|$)|wp-login\.php$)", re.I),
    re.compile(r"(^|/)(phpmyadmin|pma|cgi-bin)(/|$)", re.I),
    re.compile(r"(^|/)(server-status|actuator/env|debug/vars)(/|$)", re.I),
)
QUERY_ATTACKS = (
    re.compile(r"(?i)(?:union\s+select|select\s+.+\s+from|sleep\s*\(|benchmark\s*\()"),
    re.compile(r"(?i)(?:<script\b|javascript\s*:|onerror\s*=|onload\s*=)"),
    re.compile(r"(?i)(?:\.\./|%2e%2e%2f|%00)"),
)
WINDOW_SECONDS = 600
BLOCK_SECONDS = 900
MAX_EVENTS_PER_SOURCE = 8
MAX_TRACKED_SOURCES = 2000


class SecurityAgent:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: deque[tuple[float, str, str]] = deque(maxlen=5000)
        self._source_events: dict[str, deque[float]] = {}
        self._blocked_until: dict[str, float] = {}
        self._detected = 0
        self._blocked = 0
        self._started = time.monotonic()

    @staticmethod
    def _match(path: str, query: str) -> str | None:
        decoded_path = unquote(path or "")[:2048]
        decoded_query = unquote(query or "")[:4096]
        if "\x00" in decoded_path or "\x00" in decoded_query:
            return "null_byte_probe"
        for pattern in PROBE_PATHS:
            if pattern.search(decoded_path):
                return "sensitive_path_probe"
        for pattern in QUERY_ATTACKS:
            if pattern.search(decoded_query):
                return "malicious_query_pattern"
        return None

    def inspect(self, source: str, path: str, query: str) -> tuple[bool, str | None]:
        now = time.monotonic()
        source = (source or "unknown")[:64]
        with self._lock:
            until = self._blocked_until.get(source, 0.0)
            if until > now:
                self._blocked += 1
                return False, "temporary_containment"
            if until:
                self._blocked_until.pop(source, None)

            reason = self._match(path, query)
            if reason is None:
                return True, None

            self._detected += 1
            self._events.append((now, source, reason))
            history = self._source_events.setdefault(source, deque())
            while history and now - history[0] > WINDOW_SECONDS:
                history.popleft()
            history.append(now)
            if len(history) >= MAX_EVENTS_PER_SOURCE:
                self._blocked_until[source] = now + BLOCK_SECONDS
                self._blocked += 1
            if len(self._source_events) > MAX_TRACKED_SOURCES:
                oldest = next(iter(self._source_events))
                self._source_events.pop(oldest, None)
                self._blocked_until.pop(oldest, None)
            return False, reason

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            active = sum(1 for until in self._blocked_until.values() if until > now)
            recent = sum(1 for stamp, _, _ in self._events if now - stamp <= WINDOW_SECONDS)
            return {
                "agent": "FlowChera21 Defensive Cyber Agent",
                "mode": "metadata-only detection and temporary containment",
                "uptime_seconds": round(now - self._started, 1),
                "detections_total": self._detected,
                "blocked_requests_total": self._blocked,
                "active_temporary_blocks": active,
                "detections_last_10_minutes": recent,
                "storage": "in-memory; counters reset on process restart",
                "limitations": [
                    "Not a complete WAF or DDoS protection service.",
                    "Multi-instance deployments need shared edge rate limiting and centralized telemetry.",
                    "Does not inspect request bodies, files, or encrypted traffic.",
                ],
            }


class SecurityAgentMiddleware:
    def __init__(self, app, agent: SecurityAgent) -> None:
        self.app = app
        self.agent = agent

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        source = client[0] if client else "unknown"
        path = scope.get("path", "")
        query = scope.get("query_string", b"").decode("latin-1", errors="replace")
        allowed, reason = self.agent.inspect(source, path, query)
        if not allowed:
            # Do not echo suspicious input or identify the detection signature.
            status = 403 if reason != "temporary_containment" else 429
            body = b'{"detail":"Request blocked by automated security protection."}'
            headers = [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"cache-control", b"no-store"),
                (b"retry-after", str(BLOCK_SECONDS).encode("ascii")) if status == 429 else (b"cache-control", b"no-store"),
            ]
            await send({"type": "http.response.start", "status": status, "headers": headers})
            await send({"type": "http.response.body", "body": body})
            return
        await self.app(scope, receive, send)
