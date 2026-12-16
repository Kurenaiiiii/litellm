import math
import time
from datetime import timezone
from email.utils import parsedate_to_datetime
from typing import Final

import httpx

LIMIT: Final = 2 * 1024 * 1024
# Twelve decimal seconds digits cover every representable UTC deadline.
MAX_WAIT_SECONDS: Final = 999_999_999_999


class Retryable(OSError):
    def __init__(self, delay: str) -> None:
        self.retry_after = _retry_seconds(delay)


class Throttled(Retryable):
    pass


def _retry_seconds(raw_delay: str) -> int:
    delay: Final = raw_delay.strip()
    if delay.isascii() and delay.isdigit():
        digits: Final = delay.lstrip("0") or "0"
        return int(digits) if len(digits) <= 12 else MAX_WAIT_SECONDS
    try:
        parsed: Final = parsedate_to_datetime(delay)
        deadline: Final = parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
        return max(0, math.ceil(deadline.timestamp() - time.time()))
    except (ValueError, TypeError, OverflowError, OSError):
        return 60


class _TooLarge(ValueError):
    pass


def response_payload(response: httpx.Response) -> bytes:
    if response.status_code in (401, 403):
        raise PermissionError
    if response.status_code == 429:
        raise Throttled(response.headers.get("Retry-After") or "60")
    if response.status_code == 408 or response.status_code >= 500:
        raise Retryable(response.headers.get("Retry-After") or "0")
    if response.status_code != 200:
        raise ValueError("unexpected listing response")
    payload: Final = bytearray()
    for chunk in response.iter_bytes(65536):
        if len(payload) + len(chunk) > LIMIT:
            raise _TooLarge("discovery response too large")
        payload.extend(chunk)
    return bytes(payload)
