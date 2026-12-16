import asyncio
import os
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Final
from uuid import uuid4

import psycopg
import pytest

from litellm.proxy.agent_discovery.database import Store, Unavailable

pytestmark: Final = pytest.mark.asyncio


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
