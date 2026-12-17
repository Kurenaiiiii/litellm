from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.proxy.common_utils.credential_hydration import (
    effective_server_owned_wif_fields,
    hydrate_named_credential_authoritative,
    named_credential_wif_fields,
    resolved_credential,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.types.utils import CredentialItem


@pytest.mark.asyncio
async def test_authoritative_hydrate_returns_an_encrypted_empty_value_as_empty(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-hydration-test-salt")
    row = {
        "credential_name": "openai-wif",
        "credential_values": {
            "api_base": encrypt_value_helper(""),
            "openai_service_account_id": encrypt_value_helper("user-1"),
        },
        "credential_info": {"custom_llm_provider": "openai"},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

    with patch.object(litellm, "credential_list", []):  # test-quality-ok: the row under test must win over memory
        resolved = await hydrate_named_credential_authoritative("openai-wif", prisma)

    assert resolved is not None
    assert resolved.credential_values == {"api_base": "", "openai_service_account_id": "user-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credential_api_key, expected",
    [
        ("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token", ("api_key",)),
        ("sk-static", ()),
    ],
    ids=["oidc_reference", "static_key"],
)
async def test_attaching_a_credential_is_server_owned_only_when_its_api_key_is_an_oidc_reference(
    credential_api_key: str, expected: tuple[str, ...]
):
    credential: Final = CredentialItem(
        credential_name="admin-oidc", credential_values={"api_key": credential_api_key}, credential_info={}
    )

    with patch.object(litellm, "credential_list", [credential]):  # test-quality-ok: the in-memory list is the input
        fields = await effective_server_owned_wif_fields(
            {"model": "mistral/devstral-latest"}, {"litellm_credential_name": "admin-oidc"}, None
        )

    assert fields == expected


@pytest.mark.asyncio
async def test_a_stored_credential_whose_encrypted_api_key_is_an_oidc_reference_is_server_owned(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-hydration-test-salt")
    row = {
        "credential_name": "admin-oidc",
        "credential_values": {
            "api_key": encrypt_value_helper("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token")
        },
        "credential_info": {"custom_llm_provider": "mistral"},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

    with patch.object(litellm, "credential_list", []):  # test-quality-ok: a pod that has not loaded the row yet
        fields = await named_credential_wif_fields("admin-oidc", prisma)

    assert fields == ("api_key",)


def _bedrock_credential(**credential_values: str) -> CredentialItem:
    return CredentialItem(
        credential_name="bedrock-prod",
        display_name="Bedrock prod",
        credential_values=credential_values,
        credential_info={"custom_llm_provider": "bedrock"},
    )


def test_a_reference_is_served_as_its_secret_and_still_reads_back_as_written(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HYDRATION_TEST_ACCESS_KEY", "AKIA-from-env")
    stored: Final = _bedrock_credential(
        aws_access_key_id="os.environ/HYDRATION_TEST_ACCESS_KEY", aws_region_name="us-west-2"
    )

    served: Final = resolved_credential(stored)

    assert served.credential_values == {"aws_access_key_id": "AKIA-from-env", "aws_region_name": "us-west-2"}
    assert served.written_values == stored.credential_values
    assert (served.credential_name, served.display_name, served.credential_info, served.source) == (
        stored.credential_name,
        stored.display_name,
        stored.credential_info,
        stored.source,
    )


def test_a_secret_pointer_field_is_left_for_the_identity_source_to_read(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HYDRATION_TEST_CLIENT_SECRET", "keycloak-secret")
    pointer: Final = {"anthropic_keycloak_client_secret_ref": "os.environ/HYDRATION_TEST_CLIENT_SECRET"}

    assert resolved_credential(_bedrock_credential(**pointer)).credential_values == pointer


@pytest.mark.parametrize(
    "reference",
    ["os.environ/HYDRATION_TEST_UNSET", "os.environ/HYDRATION_TEST_EMPTY", "os.environ/oidc/no-such-provider/audience"],
    ids=["unset", "empty", "unreadable"],
)
def test_a_reference_without_a_value_stays_as_written_beside_the_ones_that_resolve(
    reference: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv("HYDRATION_TEST_UNSET", raising=False)
    monkeypatch.setenv("HYDRATION_TEST_EMPTY", "")
    monkeypatch.setenv("HYDRATION_TEST_ACCESS_KEY", "AKIA-from-env")
    written: Final = {
        "aws_secret_access_key": reference,
        "aws_access_key_id": "os.environ/HYDRATION_TEST_ACCESS_KEY",
    }

    served: Final = resolved_credential(_bedrock_credential(**written))

    assert served.credential_values == {"aws_secret_access_key": reference, "aws_access_key_id": "AKIA-from-env"}
    assert served.written_values == written
