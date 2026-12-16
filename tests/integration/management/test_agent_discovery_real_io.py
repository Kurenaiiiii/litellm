import asyncio
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.database import Conflict, Store, Unavailable
from litellm.proxy.agent_discovery.sources import Edit, create, edit, stop, sync

pytestmark: Final = pytest.mark.asyncio
AWS: Final = Source(
    provider="aws_agentcore", name="prod", identity_ref="qa", account="123456789012", region="us-east-1"
)


def isolated_store() -> Iterator[Store]:
    instance: Final = Store(os.environ["DATABASE_URL"], uuid4(), asyncio.Semaphore(2), {"qa": "aws_agentcore"})
    try:
        yield instance
    finally:
        # Invalid settings can prevent Store.transaction from opening.
        with psycopg.connect(instance.dsn) as db:
            db.execute(
                """DELETE FROM "LiteLLM_ResourceDiscoveryInventory" AS inventory
                USING "LiteLLM_ResourceDiscoverySource" AS source
                WHERE inventory.source_id=source.source_id AND source.installation_id=%s""",
                (instance.installation,),
            )
            db.execute(
                'DELETE FROM "LiteLLM_ResourceDiscoverySource" WHERE installation_id=%s', (instance.installation,)
            )
            db.execute(
                'DELETE FROM "LiteLLM_Config" WHERE param_name IN (%s,%s)',
                (instance.key, instance.key + ":initialized"),
            )


@pytest.fixture
def store() -> Iterator[Store]:
    yield from isolated_store()


MIGRATIONS: Final = Path(__file__).resolve().parents[3] / "litellm/proxy-extras/litellm_proxy_extras/migrations"
SOURCE_SQL: Final = MIGRATIONS / "20261215090000_resource_discovery/migration.sql"


@pytest.fixture
def source_schema(store: Store) -> Iterator[tuple[Store, psycopg.Connection]]:
    from psycopg import sql

    schema: Final = "partial_" + uuid4().hex
    with psycopg.connect(store.dsn, autocommit=True) as db:
        db.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            db.execute(
                sql.SQL('CREATE TABLE {}."LiteLLM_Config" (LIKE "LiteLLM_Config" INCLUDING ALL)').format(
                    sql.Identifier(schema)
                )
            )
            db.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(schema)))
            with db.transaction():
                db.execute(SOURCE_SQL.read_bytes())
            yield replace(store, schema=schema), db
        finally:
            db.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


@pytest.mark.parametrize("wrong", ["missing", "column", "predicate"])
async def test_missing_claim_index_blocks_discovery_until_repair(
    source_schema: tuple[Store, psycopg.Connection], wrong: str
) -> None:
    isolated, db = source_schema
    db.execute("DROP INDEX discovery_claim")
    if wrong == "column":
        db.execute(
            'CREATE UNIQUE INDEX discovery_claim ON "LiteLLM_ResourceDiscoverySource"(source_id) WHERE scan_id IS NOT NULL'
        )
    if wrong == "predicate":
        db.execute(
            'CREATE UNIQUE INDEX discovery_claim ON "LiteLLM_ResourceDiscoverySource"(installation_id) WHERE expires IS NOT NULL'
        )
    with pytest.raises(Unavailable):
        async with isolated.transaction(setup=True):
            pytest.fail("setup accepted a missing claim index")
    assert db.execute('SELECT * FROM "LiteLLM_Config"').fetchall() == []
    with db.transaction():
        db.execute("DROP INDEX IF EXISTS discovery_claim")
        db.execute(SOURCE_SQL.read_bytes())
    async with isolated.transaction(setup=True) as tx:
        assert tx.records == ()


async def test_transaction_uses_utc_for_lease_arithmetic(store: Store):
    from datetime import datetime, timedelta

    from psycopg.conninfo import make_conninfo

    eastern: Final = replace(store, dsn=make_conninfo(store.dsn, options="-c timezone=America/New_York"))
    async with eastern.transaction(setup=True) as tx:
        row: Final = await (await tx.db.execute("SELECT '2026-11-01 01:59:50-04'::timestamptz AS start")).fetchone()
        assert row
        start: Final = row["start"]
        assert isinstance(start, datetime)
        assert (start + timedelta(seconds=30)).timestamp() - start.timestamp() == 30


async def test_missing_switch_after_empty_stop_blocks_first_source(store: Store):
    assert (await stop(store, True, "operator")).stopped
    with psycopg.connect(store.dsn) as db:
        db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    restarted: Final = replace(store, slots=asyncio.Semaphore(2))
    with pytest.raises(Unavailable):
        await create(restarted, AWS)
    with pytest.raises(Unavailable):
        async with restarted.transaction(read=True):
            pytest.fail("lost Stop was reported as running")


async def test_sync_keeps_first_request_and_stop_clears_claim_but_keeps_wait(store: Store) -> None:
    source: Final = await create(store, AWS)
    idle: Final = await create(store, AWS.model_copy(update={"name": "idle", "region": "us-west-2"}))
    pending: Final = uuid4()
    async with store.transaction() as tx:
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET scan_id=%s, pending=%s, error='timeout', expires=now()+interval '1 hour' WHERE source_id=%s""",
            (pending, pending, source.source_id),
        )
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET result='succeeded' WHERE source_id=%s""",
            (idle.source_id,),
        )
    first: Final = await sync(store, source.source_id)
    await sync(store, source.source_id)
    async with store.transaction(read=True) as tx:
        assert tx.get(source.source_id).sync_requested == first
    await stop(store, True, "operator")
    async with store.transaction(read=True) as tx:
        stopped: Final = tx.get(source.source_id)
        assert stopped.scan_id is stopped.expires is stopped.sync_requested is None
        assert stopped.pending == pending
        assert stopped.result == "cancelled"
        assert stopped.error is None
        assert tx.get(idle.source_id).result == "succeeded"


async def test_retired_source_cannot_run_but_its_longer_wait_still_applies(store: Store) -> None:
    from datetime import timedelta

    from litellm.proxy.agent_discovery.sources import Quotas

    east: Final = await create(store, AWS)
    west: Final = await create(store, AWS.model_copy(update={"name": "west", "region": "us-west-2"}))
    async with store.transaction() as tx:
        later: Final = tx.now + timedelta(hours=2)
        await tx.db.execute(
            """UPDATE "LiteLLM_ResourceDiscoverySource"
            SET retry_after=CASE WHEN source_id=%s THEN %s ELSE %s END WHERE installation_id=%s""",
            (east.source_id, later, tx.now + timedelta(hours=1), store.installation),
        )
    await edit(store, east.source_id, Edit(revision=1, state="retired"))
    async with store.transaction(read=True) as tx:
        quotas: Final = Quotas(tx)
        assert quotas.eligible(tx.get(east.source_id)) is None
        assert quotas.eligible(tx.get(west.source_id)) == later


async def test_empty_edit_preserves_queue_and_removed_identity_can_be_paused(store: Store):
    source: Final = await create(store, AWS)
    await sync(store, source.source_id)
    with pytest.raises(ValueError, match="empty edit"):
        await edit(store, source.source_id, Edit(revision=1))
    async with store.transaction(read=True) as tx:
        assert tx.get(source.source_id).sync_requested is not None
    paused: Final = await edit(replace(store, identities={}), source.source_id, Edit(revision=1, state="paused"))
    assert paused.state == "paused"
    with pytest.raises(ValueError, match="Unknown identity"):
        await edit(replace(store, identities={}), source.source_id, Edit(revision=2, state="active"))
    with pytest.raises(ValueError, match="Unknown identity"):
        await edit(store, source.source_id, Edit(revision=2, state="retired", identity_ref="absent"))


async def test_revisions_fence_concurrent_edits_and_invalid_settings(store: Store):
    source: Final = await create(store, AWS)
    results: Final = await asyncio.gather(
        *(edit(store, source.source_id, Edit(revision=1, name=name)) for name in ("first", "second")),
        return_exceptions=True,
    )
    assert sum(isinstance(r, Conflict) for r in results) == 1
    async with store.transaction() as tx:
        assert tx.get(source.source_id).revision == 2
        assert tx.get(source.source_id).name == ("second" if isinstance(results[0], Conflict) else "first")
        await tx.db.execute('DELETE FROM "LiteLLM_Config" WHERE param_name=%s', (store.key,))
    with pytest.raises(Unavailable):
        await create(store, AWS)


@pytest.mark.parametrize(
    "stopped,timestamp",
    [
        (True, "not-a-time"),
        (True, "2026-12-01T12:34:56"),
        (True, "2026-12-01T12:34:56+00:99"),
        (True, "2026-02-30T12:34:56Z"),
        (False, "2026-12-01T12:34:56+00:00"),
    ],
)
async def test_invalid_switch_blocks_transactions(store: Store, stopped: bool, timestamp: str):
    from psycopg.types.json import Jsonb

    async with store.transaction(setup=True) as tx:
        await tx.db.execute(
            'UPDATE "LiteLLM_Config" SET param_value=%s WHERE param_name=%s',
            (Jsonb({"stopped": stopped, "stopped_at": timestamp}), store.key),
        )
    with pytest.raises(Unavailable):
        async with store.transaction():
            pytest.fail("invalid switch permitted a write transaction")
