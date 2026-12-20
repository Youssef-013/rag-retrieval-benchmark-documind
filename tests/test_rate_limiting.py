"""No network, no real sleeps: persisted pacing, headers and retry boundaries."""

from email.utils import formatdate
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.rate_limiting import (RateLimiter, RateLimitFailure, classify_error, duration,
                               get_rate_limiter, load_policy, safe_headers)


class Clock:
    def __init__(self):
        self.now = 1_000_000.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def http_error(kind="RPM", headers=None):
    error = RuntimeError("SECRET_FIXTURE_NOT_A_REAL_KEY")
    error.status_code = 429
    error.body = {"error": {"message": "Rate limit reached on " + kind}}
    error.response = SimpleNamespace(headers=headers or {})
    return error


class RateLimiterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.path = self.directory / "rate_limit_state.json"
        self.clock = Clock()
        self.policy = load_policy()
        self.limiter = self.make_limiter()
        for target in ("socket.socket.connect", "socket.create_connection"):
            guard = patch(target, side_effect=AssertionError("Network forbidden"))
            guard.start()
            self.addCleanup(guard.stop)

    def make_limiter(self):
        return RateLimiter(self.path, self.policy, clock=self.clock, sleep=self.clock.sleep)

    def response(self, headers=None):
        return SimpleNamespace(headers=headers or {})

    def test_minimum_interval_persists_across_limiter_instances(self):
        calls = []
        def operation():
            calls.append(self.clock())
            return self.response()
        self.limiter.call(operation, 100)
        self.make_limiter().call(operation, 100)
        self.assertEqual(calls, [1_000_000, 1_000_025])
        self.assertEqual(sum(self.clock.sleeps), 25)
        self.assertIs(get_rate_limiter(self.directory), get_rate_limiter(self.directory))

    def test_retry_after_seconds_and_http_date(self):
        for value in ("40", formatdate(1_000_040, usegmt=True)):
            with self.subTest(value=value):
                self.path.unlink(missing_ok=True)
                self.clock = Clock()
                self.limiter = self.make_limiter()
                operation = Mock(side_effect=[http_error(headers={"Retry-After": value}), self.response()])
                _, timing = self.limiter.call(operation, 100)
                self.assertEqual(timing["attempts"], 2)
                self.assertEqual(timing["wait_seconds"], 40)
                self.assertEqual(operation.call_count, 2)

    def test_exponential_backoff_attempt_limit_and_unknown_429(self):
        self.policy.update(backoff_base_seconds=30, backoff_max_seconds=60)
        self.limiter = self.make_limiter()
        operation = Mock(side_effect=http_error("unspecified"))
        with self.assertRaises(RateLimitFailure) as caught:
            self.limiter.call(operation, 100)
        self.assertEqual(caught.exception.code, "rate_limit_unknown")
        self.assertEqual(operation.call_count, 3)
        self.assertEqual(self.clock.sleeps, [30, 60])
        self.assertGreaterEqual(self.limiter.read()["next_allowed"], self.clock() + 60)

    def test_tpm_reset_and_positive_remaining_tokens_are_respected(self):
        self.limiter.call(lambda: self.response({"x-ratelimit-remaining-tokens": "200",
                                               "x-ratelimit-reset-tokens": "1m10s"}), 100)
        _, timing = self.limiter.call(lambda: self.response(), 300)
        self.assertEqual(timing["wait_seconds"], 70)
        self.assertEqual(self.clock.sleeps, [60, 10])

    def test_success_headers_prevent_following_call_when_tokens_exhausted(self):
        self.limiter.call(lambda: self.response({"x-ratelimit-remaining-tokens": "0",
                                               "x-ratelimit-reset-tokens": "45s"}), 100)
        _, timing = self.make_limiter().call(lambda: self.response(), 100)
        self.assertEqual(timing["wait_seconds"], 45)

    def test_daily_headers_mean_rpd_and_never_trigger_retry(self):
        operation = Mock(side_effect=http_error("TPM", {
            "x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2h"}))
        with self.assertRaises(RateLimitFailure) as caught:
            self.limiter.call(operation, 100)
        self.assertEqual(caught.exception.code, "daily_quota")
        self.assertEqual(operation.call_count, 1)
        operation.reset_mock()
        with self.assertRaises(RateLimitFailure):
            self.make_limiter().call(operation, 100)
        operation.assert_not_called()
        self.assertEqual(self.clock.sleeps, [])

    def test_daily_success_header_and_local_daily_limits_block_without_call(self):
        self.limiter.call(lambda: self.response({"x-ratelimit-remaining-requests": "0",
                                               "x-ratelimit-reset-requests": "1h"}), 100)
        operation = Mock()
        with self.assertRaises(RateLimitFailure) as caught:
            self.limiter.call(operation, 100)
        self.assertEqual(caught.exception.code, "daily_quota")
        operation.assert_not_called()
        for key, limit in (("rpd", 1), ("tpd", 150)):
            self.path.unlink()
            self.policy[key] = limit
            limiter = self.make_limiter()
            limiter.call(lambda: self.response(), 100)
            with self.assertRaises(RateLimitFailure):
                limiter.call(operation, 100)
            operation.assert_not_called()
            self.policy = load_policy()

    def test_local_rolling_token_window_and_reported_usage(self):
        _, timing = self.limiter.call(lambda: self.response(), 5000)
        self.limiter.update_usage(timing["request_id"], 7609)
        _, timing = self.limiter.call(lambda: self.response(), 500)
        self.assertEqual(timing["wait_seconds"], 60)
        self.assertEqual(self.limiter.read()["events"][0]["tokens"], 7609)

    def test_provider_limit_tokens_cannot_be_exceeded_by_reservation(self):
        self.limiter.call(lambda: self.response({"x-ratelimit-limit-tokens": "200"}), 100)
        operation = Mock()
        with self.assertRaises(RateLimitFailure) as caught:
            self.limiter.call(operation, 300)
        self.assertEqual(caught.exception.code, "token_budget")
        operation.assert_not_called()

    def test_network_and_timeout_are_not_retried_by_default(self):
        for error, code in ((ConnectionError(), "network"), (TimeoutError(), "timeout")):
            operation = Mock(side_effect=error)
            with self.assertRaises(RateLimitFailure) as caught:
                self.limiter.call(operation, 100)
            self.assertEqual(caught.exception.code, code)
            operation.assert_called_once()

    def test_network_retries_are_explicit_and_bounded(self):
        self.policy["retry_network_errors"] = True
        operation = Mock(side_effect=[ConnectionError(), self.response()])
        _, timing = self.make_limiter().call(operation, 100)
        self.assertEqual(timing["attempts"], 2)
        self.assertEqual(operation.call_count, 2)

    def test_interruption_during_backoff_retains_deadline_and_attempt_reservation(self):
        error = http_error(headers={"retry-after": "45"})
        self.limiter.sleep = Mock(side_effect=KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.limiter.call(Mock(side_effect=error), 100)
        state = self.limiter.read()
        self.assertEqual(len(state["events"]), 1)
        _, timing = self.make_limiter().call(lambda: self.response(), 100)
        self.assertEqual(timing["wait_seconds"], 45)
        self.assertEqual(len(self.limiter.read()["events"]), 2)

    def test_very_long_retry_after_stops_instead_of_retrying_early(self):
        operation = Mock(side_effect=http_error(headers={"retry-after": "3600"}))
        with self.assertRaises(RateLimitFailure) as caught:
            self.limiter.call(operation, 100)
        self.assertEqual(caught.exception.code, "rate_limit_wait")
        operation.assert_called_once()
        self.assertEqual(self.clock.sleeps, [])

    def test_classification_is_precise_when_known_and_honest_when_unknown(self):
        for kind, code in (("RPM", "rate_limit_rpm"), ("TPM", "rate_limit_tpm"),
                           ("TPD", "daily_quota"), ("RPD", "daily_quota"),
                           ("other", "rate_limit_unknown")):
            self.assertEqual(classify_error(http_error(kind)), code)

    def test_headers_are_numeric_allowlist_and_never_persist_authentication(self):
        headers = {"Authorization": "SECRET_FIXTURE_NOT_A_REAL_KEY", "retry-after": "26",
                   "x-ratelimit-remaining-tokens": "5000", "x-ratelimit-reset-tokens": "2m59.56s"}
        self.assertEqual(safe_headers(headers, self.clock())["x-ratelimit-reset-tokens"], 179.56)
        self.limiter.call(lambda: self.response(headers), 100)
        text = self.path.read_text(encoding="utf-8")
        self.assertNotIn("Authorization", text)
        self.assertNotIn("SECRET_FIXTURE_NOT_A_REAL_KEY", text)
        for bad in ("nan", "inf", "-1", "not a duration"):
            self.assertIsNone(duration(bad, self.clock()))

    def test_corrupt_state_fails_closed_and_invalid_policy_is_rejected(self):
        self.path.write_text("{}", encoding="utf-8")
        operation = Mock()
        with self.assertRaises(RateLimitFailure) as caught:
            self.limiter.call(operation, 100)
        self.assertEqual(caught.exception.code, "rate_limit_state")
        operation.assert_not_called()
        policy_path = self.directory / "policy.json"
        for field, value in (("min_interval_seconds", 24), ("max_attempts", 0),
                             ("max_attempts", True), ("retry_network_errors", "yes")):
            policy = load_policy()
            policy[field] = value
            policy_path.write_text(json.dumps(policy), encoding="utf-8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                load_policy(policy_path)


if __name__ == "__main__":
    unittest.main()
