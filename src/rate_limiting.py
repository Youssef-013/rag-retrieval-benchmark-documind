"""Shared, persistent Groq pacing with safe metadata only (standard library)."""

from copy import deepcopy
from email.utils import parsedate_to_datetime
import json
import math
import os
from pathlib import Path
import re
import tempfile
from threading import RLock
import time
from uuid import uuid4

POLICY_PATH = Path(__file__).resolve().parents[1] / "configs/generation_rate_limits.json"
FIELDS = {"min_interval_seconds", "rpm", "rpd", "tpm", "tpd", "max_attempts",
          "backoff_base_seconds", "backoff_max_seconds", "max_wait_seconds", "retry_network_errors"}
HEADER_NAMES = ("retry-after", "x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
                "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")
_SHARED = {}
_LOCK = RLock()


class RateLimitFailure(Exception):
    def __init__(self, code, retry_after_seconds=None):
        self.code = code
        self.retry_after_seconds = retry_after_seconds
        super().__init__(code)  # Fixed internal codes only, never an HTTP message.


def load_policy(path=POLICY_PATH):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(policy) != FIELDS:
        raise ValueError("Invalid rate-limit policy")
    for name, value in policy.items():
        if name == "retry_network_errors":
            if type(value) is not bool:
                raise ValueError("Invalid rate-limit policy")
        elif type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Invalid rate-limit policy")
    if (policy["min_interval_seconds"] < 25 or type(policy["max_attempts"]) is not int
            or not 1 <= policy["max_attempts"] <= 10
            or any(type(policy[k]) is not int for k in ("rpm", "rpd", "tpm", "tpd"))
            or policy["backoff_max_seconds"] < policy["backoff_base_seconds"]):
        raise ValueError("Invalid rate-limit policy")
    return policy


def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) and result >= 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def duration(value, now, *, http_date=False):
    if not isinstance(value, str):
        return None
    value = value.strip()
    seconds = number(value)
    if seconds is not None:
        return seconds
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)", value)
    if parts and "".join(n + unit for n, unit in parts) == value:
        seconds = sum(float(n) * {"ms": .001, "s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
                      for n, unit in parts)
        return seconds if math.isfinite(seconds) else None
    if http_date:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - now)
        except (ValueError, TypeError, OverflowError):
            pass
    return None


def safe_headers(headers, now):
    """Read an explicit allowlist; return numbers only, never raw HTTP headers."""
    result = {}
    if not hasattr(headers, "get"):
        return result
    for name in HEADER_NAMES:
        value = headers.get(name)
        # httpx.Headers is case-insensitive; also support plain synthetic dictionaries.
        if value is None and isinstance(headers, dict):
            value = next((v for k, v in headers.items() if str(k).lower() == name), None)
        parsed = duration(value, now, http_date=name == "retry-after") if (
            "reset" in name or name == "retry-after") else number(value)
        if parsed is not None:
            result[name] = parsed
    return result


def classify_error(error, headers=None):
    status = getattr(error, "status_code", None)
    if status in (401, 403):
        return "authentication"
    if status == 429:
        # Inspect provider text in memory solely to choose a fixed code; never persist it.
        body = getattr(error, "body", None)
        text = json.dumps(body, ensure_ascii=True) if isinstance(body, (dict, list)) else ""
        text = text.upper()
        headers = headers or {}
        if re.search(r"\b(RPD|TPD)\b|PER DAY|DAILY", text) or headers.get("x-ratelimit-remaining-requests") == 0:
            return "daily_quota"
        if re.search(r"\b(TPM|ITPM|OTPM)\b|TOKENS PER MINUTE", text) or headers.get("x-ratelimit-remaining-tokens") == 0:
            return "rate_limit_tpm"
        if re.search(r"\bRPM\b|REQUESTS PER MINUTE", text):
            return "rate_limit_rpm"
        return "rate_limit_unknown"
    if isinstance(error, TimeoutError) or type(error).__name__ == "APITimeoutError":
        return "timeout"
    if isinstance(error, ConnectionError) or type(error).__name__ == "APIConnectionError":
        return "network"
    return "api"


class RateLimiter:
    """One sequential writer per state file; reserve attempts before contacting Groq."""

    def __init__(self, state_path, policy=None, *, clock=None, sleep=None):
        self.path = Path(state_path)
        self.policy = deepcopy(policy if policy is not None else load_policy())
        self.clock = clock or time.time
        self.sleep = sleep or time.sleep
        self.lock = RLock()

    def read(self):
        if not self.path.exists():
            return {"version": 1, "events": [], "next_allowed": 0, "daily_until": 0,
                    "tokens_remaining": None, "tokens_reset": 0, "token_limit": None,
                    "requests_remaining": None, "requests_reset": 0, "request_limit": None}
        try:
            state = json.loads(self.path.read_text(encoding="utf-8"))
            if set(state) != {"version", "events", "next_allowed", "daily_until", "tokens_remaining",
                              "tokens_reset", "token_limit", "requests_remaining", "requests_reset", "request_limit"} or state["version"] != 1:
                raise ValueError()
            if any(number(state[k]) is None for k in ("next_allowed", "daily_until", "tokens_reset", "requests_reset")):
                raise ValueError()
            if any(state[k] is not None and number(state[k]) is None for k in
                   ("tokens_remaining", "token_limit", "requests_remaining", "request_limit")):
                raise ValueError()
            for event in state["events"]:
                if (set(event) != {"id", "at", "tokens"} or not re.fullmatch(r"[0-9a-f]{32}", event["id"])
                        or any(number(event[k]) is None for k in ("at", "tokens"))):
                    raise ValueError()
            return state
        except Exception:
            raise RateLimitFailure("rate_limit_state") from None

    def save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(state, handle, allow_nan=False)
            os.replace(temporary, self.path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def reserve(self, tokens):
        now = self.clock()
        state = self.read()
        state["events"] = [e for e in state["events"] if e["at"] > now - 86400]
        if state["daily_until"] > now:
            raise RateLimitFailure("daily_quota", state["daily_until"] - now)
        if state["requests_remaining"] == 0 and state["requests_reset"] > now:
            raise RateLimitFailure("daily_quota", state["requests_reset"] - now)
        rpd = min(self.policy["rpd"], state["request_limit"]) if state["request_limit"] is not None else self.policy["rpd"]
        if len(state["events"]) >= rpd or sum(e["tokens"] for e in state["events"]) + tokens > self.policy["tpd"]:
            raise RateLimitFailure("daily_quota")
        tpm = min(self.policy["tpm"], state["token_limit"]) if state["token_limit"] is not None else self.policy["tpm"]
        if tokens > tpm:
            raise RateLimitFailure("token_budget")
        minute = [e for e in state["events"] if e["at"] > now - 60]
        deadline = state["next_allowed"]
        if state["tokens_reset"] > now and state["tokens_remaining"] is not None and state["tokens_remaining"] < tokens:
            deadline = max(deadline, state["tokens_reset"])
        while len(minute) >= self.policy["rpm"] or sum(e["tokens"] for e in minute) + tokens > tpm:
            deadline = max(deadline, minute.pop(0)["at"] + 60)
        delay = max(0, deadline - now)
        if delay > self.policy["max_wait_seconds"]:
            raise RateLimitFailure("rate_limit_wait", delay)
        waited = 0
        while delay > 0:
            self.sleep(min(delay, 60))
            waited = max(0, self.clock() - now)
            delay = max(0, deadline - self.clock())
        # Re-read after waiting: interruption never creates a new event until ready.
        state = self.read()
        now = self.clock()
        state["events"] = [e for e in state["events"] if e["at"] > now - 86400]
        event = {"id": uuid4().hex, "at": now, "tokens": tokens}
        state["events"].append(event)
        state["next_allowed"] = now + self.policy["min_interval_seconds"]
        if state["tokens_reset"] <= now:
            state["tokens_remaining"] = None
        elif state["tokens_remaining"] is not None:
            state["tokens_remaining"] = max(0, state["tokens_remaining"] - tokens)
        if state["requests_remaining"] is not None:
            state["requests_remaining"] = max(0, state["requests_remaining"] - 1)
        self.save(state)
        return event["id"], waited

    def observe(self, headers, code=None, backoff=0):
        state = self.read()
        now = self.clock()
        delay = max(headers.get("retry-after", 0), backoff)
        if "x-ratelimit-limit-tokens" in headers:
            state["token_limit"] = headers["x-ratelimit-limit-tokens"]
        if "x-ratelimit-limit-requests" in headers:
            state["request_limit"] = headers["x-ratelimit-limit-requests"]
        if "x-ratelimit-remaining-tokens" in headers:
            state["tokens_remaining"] = headers["x-ratelimit-remaining-tokens"]
            state["tokens_reset"] = now + headers.get("x-ratelimit-reset-tokens", 60)
        if "x-ratelimit-remaining-requests" in headers:
            state["requests_remaining"] = headers["x-ratelimit-remaining-requests"]
            state["requests_reset"] = now + headers.get("x-ratelimit-reset-requests", 86400)
        if headers.get("x-ratelimit-remaining-tokens") == 0 or code == "rate_limit_tpm":
            delay = max(delay, headers.get("x-ratelimit-reset-tokens", 60))
        if headers.get("x-ratelimit-remaining-requests") == 0 or code == "daily_quota":
            state["daily_until"] = max(state["daily_until"], now + max(
                headers.get("retry-after", 0), headers.get("x-ratelimit-reset-requests", 86400)))
        state["next_allowed"] = max(state["next_allowed"], now + delay)
        self.save(state)

    def update_usage(self, request_id, tokens):
        if type(tokens) is not int or tokens < 0:
            return
        with self.lock:
            state = self.read()
            for event in state["events"]:
                if event["id"] == request_id:
                    event["tokens"] = tokens
            self.save(state)

    def call(self, operation, tokens):
        with self.lock:
            waited = elapsed = 0
            for attempt in range(1, self.policy["max_attempts"] + 1):
                request_id, delay = self.reserve(tokens)
                waited += delay
                start = self.clock()
                try:
                    response = operation()
                except Exception as error:
                    elapsed += max(0, self.clock() - start)
                    response = getattr(error, "response", None)
                    headers = safe_headers(getattr(response, "headers", None), self.clock())
                    code = classify_error(error, headers)
                    backoff = min(self.policy["backoff_max_seconds"],
                                  self.policy["backoff_base_seconds"] * 2 ** (attempt - 1))
                    self.observe(headers, code, backoff)
                    retry = code in ("rate_limit_rpm", "rate_limit_tpm", "rate_limit_unknown") or (
                        self.policy["retry_network_errors"] and code in ("network", "timeout"))
                    if not retry or attempt == self.policy["max_attempts"]:
                        raise RateLimitFailure(code) from None
                    continue
                elapsed += max(0, self.clock() - start)
                self.observe(safe_headers(getattr(response, "headers", None), self.clock()))
                return response, {"attempts": attempt, "wait_seconds": waited,
                                  "api_seconds": elapsed, "request_id": request_id}


def get_rate_limiter(cache_directory):
    path = Path(cache_directory).resolve() / "rate_limit_state.json"
    with _LOCK:
        if path not in _SHARED:
            _SHARED[path] = RateLimiter(path)
        return _SHARED[path]
