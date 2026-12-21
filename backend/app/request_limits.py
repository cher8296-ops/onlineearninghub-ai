"""Bound request bodies before Starlette parses multipart or JSON payloads.

The middleware buffers at most the configured request limit, then replays the
bounded body to the application. This also covers chunked requests without a
Content-Length header and prevents oversized multipart bodies reaching the
temporary-file parser.
"""
from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from starlette.responses import JSONResponse

ASGIApp = Callable[[dict[str, Any], Callable[..., Awaitable[dict[str, Any]]], Callable[..., Awaitable[None]]], Awaitable[None]]


class RequestBodyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        upload_limit: int = 9 * 1024 * 1024,
        api_limit: int = 64 * 1024,
        upload_paths: frozenset[str] = frozenset({"/files/extract", "/files/spreadsheet"}),
    ) -> None:
        self.app = app
        self.upload_limit = upload_limit
        self.api_limit = api_limit
        self.upload_paths = upload_paths

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http" or scope.get("method") != "POST":
            await self.app(scope, receive, send)
            return

        limit = self.upload_limit if scope.get("path") in self.upload_paths else self.api_limit
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        raw_length = headers.get("content-length")
        if raw_length is not None:
            try:
                declared_length = int(raw_length)
            except (TypeError, ValueError):
                await JSONResponse(
                    {"detail": "Invalid Content-Length header."},
                    status_code=400,
                    headers={"Cache-Control": "no-store"},
                )(scope, receive, send)
                return
            if declared_length < 0 or declared_length > limit:
                await self._too_large(scope, receive, send)
                return

        chunks: list[bytes] = []
        total = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            chunk = message.get("body", b"")
            total += len(chunk)
            if total > limit:
                await self._too_large(scope, receive, send)
                return
            if chunk:
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        body = b"".join(chunks)
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    @staticmethod
    async def _too_large(scope, receive, send) -> None:
        await JSONResponse(
            {"detail": "Request body exceeds the allowed size."},
            status_code=413,
            headers={"Cache-Control": "no-store"},
        )(scope, receive, send)
