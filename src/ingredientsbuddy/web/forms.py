"""Size-capped form parsing for the label-photo routes.

Starlette's `request.form()` reads a body of any size when no Content-Length is sent (chunked
uploads), and spools file parts over 1 MB to a temporary file. These helpers read at most `cap`
bytes, refusing anything longer, and parse photo uploads entirely in memory, so a shopper's photo
never touches the disk.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import Request
from starlette.datastructures import FormData
from starlette.formparsers import MultiPartException, MultiPartParser


class BodyTooLarge(Exception):
    """The request body is longer than the route allows."""


class BadForm(Exception):
    """The body isn't a form this route can parse."""


async def capped_body(request: Request, cap: int) -> bytes:
    """The whole body, or BodyTooLarge as soon as it passes `cap` bytes (Content-Length or not)."""
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > cap:
        raise BodyTooLarge
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > cap:
            raise BodyTooLarge
        chunks.append(chunk)
    body = b"".join(chunks)
    request._body = body  # Starlette's own cache: later form()/body() calls reuse it
    return body


async def capped_form(request: Request, cap: int, max_fields: int = 40) -> FormData:
    """A urlencoded form of at most `cap` bytes, with no file parts."""
    await capped_body(request, cap)
    return await request.form(max_files=0, max_fields=max_fields)


class _InMemoryParser(MultiPartParser):
    spool_max_size = 2**62  # never roll over to a temporary file; the body is capped already


async def capped_multipart(request: Request, cap: int, max_files: int, max_fields: int) -> FormData:
    """A multipart form of at most `cap` bytes, with every part held in memory."""
    body = await capped_body(request, cap)
    if not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise BadForm

    async def stream() -> AsyncGenerator[bytes, None]:
        yield body

    parser = _InMemoryParser(
        request.headers, stream(), max_files=max_files, max_fields=max_fields, max_part_size=cap
    )
    try:
        return await parser.parse()
    except MultiPartException as exc:
        raise BadForm from exc
