"""Bounds on request bodies, enforced before anything is parsed or authenticated."""

from __future__ import annotations

from fastapi import HTTPException
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

JSON_LIMIT = 1 << 20
FORM_OVERHEAD = 1 << 20


class BodyLimit:
    """Refuse oversized bodies, and file uploads that carry no credentials at all.

    The declared length is checked first; the bytes that really arrive are counted as well.
    """

    def __init__(self, app: ASGIApp, max_upload_bytes: int) -> None:
        self.app, self.max_upload_bytes = app, max_upload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope["headers"]}
        upload = headers.get(b"content-type", b"").lower().startswith(b"multipart/")
        limit = self.max_upload_bytes + FORM_OVERHEAD if upload else JSON_LIMIT
        declared = headers.get(b"content-length", b"0")
        status, detail = 0, ""
        if upload and b"cookie" not in headers and b"authorization" not in headers:
            status, detail = 401, "sign in required"
        elif not declared.isdigit() or int(declared) > limit:
            status, detail = 413, f"request body is larger than {limit >> 20} MB"
        if status:
            await JSONResponse({"detail": detail, "request_id": ""}, status)(scope, receive, send)
            return
        received = 0

        async def counted() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise HTTPException(413, f"request body is larger than {limit >> 20} MB")
            return message

        await self.app(scope, counted, send)
