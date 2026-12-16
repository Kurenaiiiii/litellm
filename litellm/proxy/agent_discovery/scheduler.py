import asyncio
import os
from collections.abc import Mapping
from dataclasses import replace
from typing import Final

import psycopg

from .database import Store, Unavailable
from .scans import Claim, Expired, finish, renew
from .supervisor import Dispatch, Outcome, complete_cleanup, run

_ENV: Final = {
    "aws_agentcore": ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"),
    "vertex_ai": ("GOOGLE_APPLICATION_CREDENTIALS",),
    "azure_foundry": ("AZURE_CLIENT_ID", "AZURE_TENANT_ID", "AZURE_CLIENT_SECRET"),
}


def environment(store: Store, work: Claim) -> Mapping[str, str]:
    source: Final = work.record
    if store.identities.get(source.identity_ref) != source.provider:
        raise ValueError("Unknown identity")
    prefix: Final = f"LITELLM_DISCOVERY_{source.identity_ref.upper()}_"
    keys: Final = _ENV[source.provider]
    selected: Final = {name: os.environ[prefix + name] for name in keys if os.getenv(prefix + name)}
    if any(name not in selected for name in keys if name != "AWS_SESSION_TOKEN"):
        raise ValueError("Missing identity")
    return selected


async def monitor(store: Store, work: Claim, task: asyncio.Task[Outcome]) -> Outcome | None:
    try:
        while not task.done():
            done, _ = await asyncio.wait((task,), timeout=5)
            if not done and not await renew(store, work):
                break
    except (psycopg.errors.LockNotAvailable, asyncio.TimeoutError):
        if not task.done():
            raise
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return None if task.cancelled() else task.result()


async def attempt_scan(store: Store, work: Claim) -> Outcome | None:
    try:
        credentials: Final = environment(store, work)
    except ValueError:
        return Outcome("denied")
    dispatch: Final = Dispatch(lambda send: renew(store, work, send))
    try:
        if not await renew(store, work):
            return Outcome("internal")
        task: Final = asyncio.create_task(run(work.record.source(), credentials, dispatch))
        outcome: Final = await monitor(store, work, task)
    except asyncio.CancelledError:
        if dispatch.interrupted is not None:
            await _settle_on_shutdown(store, work, dispatch.interrupted)
        raise
    except (psycopg.Error, asyncio.TimeoutError, Unavailable, OSError):
        if dispatch.interrupted is None:
            raise
        return dispatch.interrupted
    if outcome is None:
        return dispatch.interrupted
    if outcome.receipt or dispatch.interrupted is None:
        return outcome
    # No provider call is outstanding. Keep the child's failure for the pause policy.
    if dispatch.interrupted.failure == "internal":
        return replace(outcome, receipt=True)
    return dispatch.interrupted


async def execute(store: Store, work: Claim) -> None:
    outcome: Final = await attempt_scan(store, work)
    if outcome is not None:
        try:
            await _settle(store, work, outcome)
        except asyncio.CancelledError:
            await _settle_on_shutdown(store, work, outcome)
            raise


async def _settle_on_shutdown(store: Store, work: Claim, outcome: Outcome) -> None:
    # A commit with a lost acknowledgement is safe to retry. Only the matching pending ID can settle.
    cleanup: Final = asyncio.wait_for(_settle(store, work, outcome, budget=10.0), timeout=10.0)
    await complete_cleanup(asyncio.create_task(cleanup), cancelling=True)


async def _settle(store: Store, work: Claim, outcome: Outcome, *, budget: float = 30.0) -> None:
    deadline: Final = asyncio.get_running_loop().time() + budget
    delay = 0.25  # rebind-ok: capped backoff within the settlement budget
    while True:
        try:
            await finish(
                store, work, agents=outcome.agents, failure=outcome.failure, wait=outcome.wait, receipt=outcome.receipt
            )
        except (psycopg.errors.LockNotAvailable, Expired, asyncio.TimeoutError):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise
            await asyncio.sleep(min(delay, remaining))
            delay = min(delay * 2, 1.0)
        else:
            return
