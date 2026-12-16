import time
from typing import Final
from unittest.mock import patch

import httpx
import pytest

from litellm.proxy.agent_discovery.cloud import Retryable, Throttled, response_payload


@pytest.mark.parametrize(
    ("delay", "expected"),
    [("Fri, 31 Dec 9999 23:59:59 GMT", 253402300799), ("3000000000", 3000000000), ("9" * 5000, 999_999_999_999)],
    ids=["last-http-date", "past-signed-integer", "past-calendar"],
)
def test_long_provider_wait_preserves_the_deadline(delay: str, expected: int):
    response: Final = httpx.Response(429, headers={"Retry-After": delay})
    with patch("time.time", return_value=0), pytest.raises(Throttled) as error:
        response_payload(response)
    assert error.value.retry_after == expected


def test_throttle_has_priority_over_body_parsing():
    response: Final = httpx.Response(429, headers={"Retry-After": "90"}, stream=httpx.ByteStream(b"not json"))
    with pytest.raises(Throttled) as error:
        response_payload(response)
    assert error.value.retry_after == 90
    assert not response.is_stream_consumed


@pytest.mark.parametrize("status", [408, 429, 503])
@pytest.mark.parametrize("date", ["Sun Nov  6 08:49:37 1994", "Sun, 06 Nov 1994 08:49:37 GMT"])
def test_http_date_wait_uses_utc_and_rounds_up(status: int, date: str):
    response: Final = httpx.Response(status, headers={"Retry-After": date})
    try:
        with pytest.MonkeyPatch.context() as env, patch("time.time", return_value=784111687.5):
            env.setenv("TZ", "Asia/Tokyo")
            time.tzset()
            with pytest.raises(Throttled if status == 429 else Retryable) as error:
                response_payload(response)
            assert error.value.retry_after == 90
    finally:
        time.tzset()


@pytest.mark.parametrize("status", [401, 403])
def test_denied_listing_rejects_an_empty_page(status: int):
    with pytest.raises(PermissionError):
        response_payload(httpx.Response(status, json={}))


def test_only_complete_responses_within_the_byte_limit_are_accepted():
    payload: Final = b"a" * (2 * 1024 * 1024)
    assert response_payload(httpx.Response(200, content=payload)) == payload
    with pytest.raises(ValueError, match="too large"):
        response_payload(httpx.Response(200, content=payload + b"b"))
    with pytest.raises(ValueError, match="unexpected"):
        response_payload(httpx.Response(206, content=payload))
