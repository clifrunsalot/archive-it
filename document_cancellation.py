"""Cooperative cancellation for a single browser request."""

import asyncio
from collections.abc import Awaitable
from contextvars import ContextVar
from threading import Event
from typing import TypeVar

T = TypeVar("T")
request_cancellation: ContextVar[Event | None] = ContextVar("request_cancellation", default=None)


class RequestCancelled(Exception):
    """The current request was cancelled before publishing a result."""


def check_cancelled() -> None:
    event = request_cancellation.get()
    if event is not None and event.is_set():
        raise RequestCancelled("Request cancelled.")


async def await_cancellable(awaitable: Awaitable[T]) -> T:
    event = request_cancellation.get()
    if event is None:
        return await awaitable
    task = asyncio.ensure_future(awaitable)
    try:
        while not task.done():
            check_cancelled()
            await asyncio.wait({task}, timeout=0.1)
        check_cancelled()
        return await task
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        elif not task.cancelled():
            task.exception()
