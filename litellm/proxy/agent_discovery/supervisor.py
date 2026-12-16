import asyncio
import signal
import sys
from asyncio.subprocess import Process
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Final

from .contracts import Agent, Page
from .scans import Failure

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout


@dataclass(frozen=True, slots=True)
class Outcome:
    failure: Failure | None
    agents: tuple[Agent, ...] | None = None
    wait: int = 0
    receipt: bool = True


def _unexpected_exit(code: int, *, receipt: bool) -> Outcome:
    return Outcome("limit" if code == -signal.SIGXCPU else "crash", receipt=receipt)


def _failure(frame: bytes) -> Outcome | None:
    if frame == b"throttled\n" or frame.startswith((b"throttled ", b"transient ")):
        kind, _, delay = frame.removesuffix(b"\n").partition(b" ")
        if not delay.isdigit() or len(delay) > 12:
            return Outcome("invalid", receipt=False)
        return Outcome("throttled" if kind == b"throttled" else "transient", wait=int(delay))
    if frame == b"timeout\n":
        return Outcome("timeout", receipt=False)
    if frame == b"denied\n":
        return Outcome("denied")
    if frame == b"transient\n":
        return Outcome("transient", receipt=False)
    if frame == b"scope\n":
        return Outcome("scope")
    if frame == b"invalid\n":
        return Outcome("invalid")
    return None


@dataclass(slots=True)
class Dispatch:
    renew: Callable[[Callable[[], None]], Awaitable[bool]] | None = None
    # Only an unsent request or a confirmed reply can release the quota on interruption.
    interrupted: Outcome | None = Outcome("internal")

    async def enqueue(self, child: Process, payload: bytes) -> bool:
        def send() -> None:
            # Stop cannot commit between ownership verification and a page request.
            if child.stdin is None or child.stdin.is_closing() or child.returncode is not None:
                raise BrokenPipeError
            try:
                child.stdin.write(payload)
            except RuntimeError as error:
                raise BrokenPipeError from error
            # The child must wait for permission even after receiving a source or cursor.
            if payload == b"go\n":
                self.interrupted = None

        if self.renew is not None:
            return await self.renew(send)
        send()
        return True

    async def read_page(self, child: Process, payload: bytes) -> tuple[Page | Outcome, int]:
        if child.stdout is None:
            raise RuntimeError("Missing child stdout")
        async with timeout(8):
            while await self.enqueue(child, payload):
                try:
                    frame = await child.stdout.readuntil()
                except asyncio.LimitOverrunError:
                    return Outcome("limit", receipt=False), 0
                except asyncio.IncompleteReadError:
                    return _unexpected_exit(await child.wait(), receipt=False), 0
                reply = self.receive(frame)
                if reply is not None:
                    return reply, len(frame)
                payload = b"go\n"  # rebind-ok: authorize one more provider call within this page
        return Outcome("internal"), 0

    def receive(self, frame: bytes) -> Page | Outcome | None:
        if frame == b"continue\n":
            self.interrupted = Outcome("internal")
            return None
        if failure := _failure(frame):
            if failure.receipt:
                self.interrupted = failure
            return failure
        page: Final = Page.model_validate_json(frame)
        self.interrupted = Outcome("internal")
        return page
