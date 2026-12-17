import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import google.auth
import pytest
from google.auth.credentials import Credentials
from pydantic import BaseModel, ConfigDict

import litellm
import litellm.proxy.proxy_server
from litellm.secret_managers import secret_manager_handler
from litellm.secret_managers.cyberark_secret_manager import CyberArkSecretManager
from litellm.secret_managers.google_secret_manager import GoogleSecretManager
from litellm.secret_managers.hashicorp_secret_manager import HashicorpSecretManager
from litellm.secret_managers.secret_manager_handler import async_get_secret_from_manager, get_secret_from_manager
from litellm.types.secret_managers.main import KeyManagementSystem


def _azure_exception_types() -> tuple[type[Exception], type[Exception]]:
    try:
        from azure.core.exceptions import (
            HttpResponseError,
            ResourceNotFoundError,
        )
    except ImportError:
        return Exception, Exception
    return HttpResponseError, ResourceNotFoundError


_AZURE_EXCEPTION_TYPES: Final[tuple[type[Exception], type[Exception]]] = _azure_exception_types()
AzureHttpResponseError: Final[type[Exception]] = _AZURE_EXCEPTION_TYPES[0]
AzureResourceNotFoundError: Final[type[Exception]] = _AZURE_EXCEPTION_TYPES[1]


class FixtureResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: int
    body: dict[str, object]


class FixtureExpected(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: str | None = None
    missing: bool = False
    error: bool = False


class FixtureCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    secret_name: str
    response: FixtureResponse
    expected: FixtureExpected


class Fixture(BaseModel):
    model_config = ConfigDict(frozen=True)

    cases: tuple[FixtureCase, ...]


@dataclass(frozen=True, slots=True)
class FakeSecret:
    value: str | None


@dataclass(frozen=True, slots=True)
class FakeAzureKeyVaultClient:
    status: int
    value: str | None

    def get_secret(self, name: str) -> FakeSecret:
        if self.status == 404:
            raise AzureResourceNotFoundError()
        if self.status != 200:
            raise AzureHttpResponseError()
        return FakeSecret(value=self.value)


FIXTURE_PATH: Path = (
    Path(__file__).parents[3]
    / "litellm/rust/crates/secrets-azure/tests/fixtures/key_vault_parity.json"
)


def test_azure_key_vault_matches_rust_parity_fixture() -> None:
    fixture: Fixture = Fixture.model_validate_json(FIXTURE_PATH.read_text())
    for case in fixture.cases:
        value: object = case.response.body.get("value")
        secret: str | None = value if isinstance(value, str) else None
        client: FakeAzureKeyVaultClient = FakeAzureKeyVaultClient(
            status=case.response.status,
            value=secret,
        )
        if case.expected.missing or case.expected.error:
            with pytest.raises(
                AzureResourceNotFoundError if case.expected.missing else AzureHttpResponseError
            ):
                get_secret_from_manager(
                    secret_name=case.secret_name,
                    key_manager=KeyManagementSystem.AZURE_KEY_VAULT.value,
                    client=client,
                )
            continue

        result: str | None = get_secret_from_manager(
            secret_name=case.secret_name,
            key_manager=KeyManagementSystem.AZURE_KEY_VAULT.value,
            client=client,
        )
        assert result == case.expected.value


@pytest.mark.asyncio
async def test_google_secret_manager_reads_can_finish_while_vault_is_busy() -> None:
    vault_started: Final = threading.Event()
    release_vault: Final = threading.Event()

    class VaultClient:
        def sync_read_secret(self, secret_name: str) -> str:
            vault_started.set()
            assert release_vault.wait(timeout=10), "The test did not release the Vault read"
            return "vault value"

    class GoogleSecretManagerClient:
        def get_secret_from_google_secret_manager(self, secret_name: str) -> str:
            return "google value"

    pending_vault: Final = asyncio.create_task(
        async_get_secret_from_manager(VaultClient(), KeyManagementSystem.HASHICORP_VAULT.value, "example")
    )
    try:
        assert await asyncio.to_thread(vault_started.wait, 5)
        assert await asyncio.wait_for(
            async_get_secret_from_manager(
                GoogleSecretManagerClient(), KeyManagementSystem.GOOGLE_SECRET_MANAGER.value, "example"
            ),
            timeout=5,
        ) == "google value"
    finally:
        release_vault.set()
        assert await pending_vault == "vault value"


class _UnusedCredentials(Credentials):
    def refresh(self, request: object) -> None:
        self.token = "unused"


def _vault_holding(monkeypatch: pytest.MonkeyPatch, secret_name: str, value: str) -> HashicorpSecretManager:
    monkeypatch.setenv("HCP_VAULT_TOKEN", "handler-test-token")
    manager: Final = HashicorpSecretManager()
    manager.cache.set_cache(manager._build_secret_target(secret_name, None)["url"], {"data": {"data": {"key": value}}})
    return manager


def _cyberark_holding(monkeypatch: pytest.MonkeyPatch, secret_name: str, value: str) -> CyberArkSecretManager:
    for name, setting in {
        "CYBERARK_API_BASE": "https://conjur.handler-test",
        "CYBERARK_ACCOUNT": "handler-test",
        "CYBERARK_USERNAME": "handler-test",
        "CYBERARK_API_KEY": "handler-test",
    }.items():
        monkeypatch.setenv(name, setting)
    manager: Final = CyberArkSecretManager()
    manager.cache.set_cache(secret_name, value)
    return manager


def _google_holding(monkeypatch: pytest.MonkeyPatch, secret_name: str, value: str) -> GoogleSecretManager:
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (_UnusedCredentials(), "handler-test"))
    monkeypatch.setenv("GOOGLE_SECRET_MANAGER_PROJECT_ID", "handler-test")
    monkeypatch.delenv("GOOGLE_SECRET_MANAGER_ALWAYS_READ_SECRET_MANAGER", raising=False)
    manager: Final = GoogleSecretManager()
    manager.cache.set_cache(secret_name, value)
    return manager


@pytest.mark.parametrize(
    ("holding", "key_manager", "busy"),
    [
        (_vault_holding, KeyManagementSystem.HASHICORP_VAULT, secret_manager_handler._SYNC_SECRET_MANAGER_LOCK),
        (_cyberark_holding, KeyManagementSystem.CYBERARK, secret_manager_handler._SYNC_SECRET_MANAGER_LOCK),
        (
            _google_holding,
            KeyManagementSystem.GOOGLE_SECRET_MANAGER,
            secret_manager_handler._GOOGLE_SECRET_MANAGER_LOCK,
        ),
    ],
    ids=["vault", "cyberark", "google"],
)
@pytest.mark.parametrize(
    "stored",
    ["cached-value", '{"type": "service_account", "project_id": "handler-test"}', "12345"],
    ids=["text", "json", "digits"],
)
def test_a_cached_secret_is_read_as_stored_while_another_thread_waits_on_the_secret_manager(
    holding: Callable[[pytest.MonkeyPatch, str, str], object],
    key_manager: KeyManagementSystem,
    busy: AbstractContextManager[bool],
    stored: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    client: Final = holding(monkeypatch, "HANDLER_TEST_CACHED", stored)
    held: Final = threading.Event()
    release: Final = threading.Event()

    def wait_on_the_secret_manager() -> None:
        with busy:
            held.set()
            assert release.wait(timeout=30), "The test did not release the secret manager"

    readers: Final = ThreadPoolExecutor(max_workers=2)
    waiting: Final = readers.submit(wait_on_the_secret_manager)
    try:
        assert held.wait(timeout=5)
        cached: Final = readers.submit(get_secret_from_manager, client, key_manager.value, "HANDLER_TEST_CACHED")
        value: Final = cached.result(timeout=5)
    finally:
        release.set()
        readers.shutdown()
    waiting.result()
    assert value == stored


@pytest.mark.parametrize(
    ("holding", "key_manager", "read"),
    [
        (_vault_holding, KeyManagementSystem.HASHICORP_VAULT, "sync_read_secret"),
        (_cyberark_holding, KeyManagementSystem.CYBERARK, "sync_read_secret"),
        (_google_holding, KeyManagementSystem.GOOGLE_SECRET_MANAGER, "get_secret_from_google_secret_manager"),
    ],
    ids=["vault", "cyberark", "google"],
)
def test_a_background_read_that_hangs_never_holds_up_a_read_outside_it(
    holding: Callable[[pytest.MonkeyPatch, str, str], object],
    key_manager: KeyManagementSystem,
    read: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm.proxy.proxy_server, "premium_user", True)
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    client: Final = holding(monkeypatch, "HANDLER_TEST_CACHED", "cached-value")
    hung: Final = threading.Event()
    release: Final = threading.Event()

    def answer(secret_name: str, **_: object) -> str:
        if secret_name == "HANDLER_TEST_HUNG":
            hung.set()
            assert release.wait(timeout=30), "The test did not release the hung read"
        return f"{secret_name}-value"

    monkeypatch.setattr(client, read, answer)

    def read_in_background() -> str | None:
        with secret_manager_handler.reading_in_background():
            return get_secret_from_manager(client, key_manager.value, "HANDLER_TEST_HUNG")

    readers: Final = ThreadPoolExecutor(max_workers=2)
    background: Final = readers.submit(read_in_background)
    try:
        assert hung.wait(timeout=5)
        outside: Final = readers.submit(get_secret_from_manager, client, key_manager.value, "HANDLER_TEST_UNCACHED")
        value: Final = outside.result(timeout=5)
    finally:
        release.set()
        readers.shutdown()
    assert (background.result(), value) == ("HANDLER_TEST_HUNG-value", "HANDLER_TEST_UNCACHED-value")
