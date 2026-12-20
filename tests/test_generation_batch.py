"""Offline batch tests: real orchestration/cache, synthetic retrieval and Gemini."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from src import generation_batch as batch
from src.rate_limiting import RateLimiter, load_policy
from src.generation import (Generator, GenerationError, ROOT, canonical,
                            load_record, load_settings, save_record)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.secret = "FAKE_BATCH_TEST_CREDENTIAL_NEVER_REAL"
        guard = patch.dict(os.environ, {"GEMINI_API_KEY": self.secret}, clear=True)
        guard.start()
        self.addCleanup(guard.stop)
        loader = patch("src.generation.load_environment")
        loader.start()
        self.addCleanup(loader.stop)
        for target in ("socket.socket.connect", "socket.create_connection"):
            guard = patch(target, side_effect=AssertionError("Network forbidden"))
            guard.start()
            self.addCleanup(guard.stop)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.settings = load_settings()
        self.settings["cache_dir"] = str(self.directory)
        self.questions, self.questions_sha = batch.load_questions()
        self.identity = lambda s, q: {"schema": 2, "provider": "gemini", "model": s["model"], "question": q, "settings": deepcopy(s), "fixture": "synthetic"}
        for target in ("src.generation.compute_identity", "src.generation_batch.compute_identity"):
            guard = patch(target, side_effect=self.identity)
            guard.start()
            self.addCleanup(guard.stop)
        text = "Passage artificiel réservé aux tests, sans valeur expérimentale."
        self.retriever = Mock()
        self.retriever.search.return_value = [
            {"rank": i, "id": f"test-{i}", "document_id": "test", "score": 0.8,
             "text": text, "start_char": 0, "end_char": len(text),
             "source": {"title": "Fixture", "url": "https://example.invalid"}}
            for i in range(1, 4)]
        guard = patch("src.generation.open_retriever", return_value=self.retriever)
        self.open_mock = guard.start()
        self.addCleanup(guard.stop)
        self.client = Mock()
        self.client.models.generate_content.return_value = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(
                text="Réponse synthétique. [S1]", thought=False)]), finish_reason="STOP")],
            model_version=self.settings["model"], prompt_feedback=None,
            usage_metadata=SimpleNamespace(prompt_token_count=12, candidates_token_count=8, total_token_count=20))
        self.factory = Mock(return_value=self.client)
        self.limiter = Mock(policy={})
        self.limiter.call.side_effect = lambda operation, tokens: (operation(), {
            "api_seconds": 0.01, "attempts": 1, "wait_seconds": 0, "request_id": "test"})
        limiter_patch = patch("src.generation.get_rate_limiter", return_value=self.limiter)
        limiter_patch.start()
        self.addCleanup(limiter_patch.stop)
        self.engine = Generator(self.settings, client_factory=self.factory)

    def run_batch(self, **kwargs):
        return batch.run_batch(self.settings, generator=self.engine, **kwargs)

    def test_frozen_twenty_questions_and_forty_references(self):
        before = (ROOT / "data/annotations/questions.json").read_bytes()
        self.assertEqual(sha256(before).hexdigest(), self.questions_sha)
        self.assertEqual(len(self.questions), 20)
        self.assertEqual(len({q["question"] for q in self.questions}), 20)
        self.assertEqual(sum(len(q["references"]) for q in self.questions), 40)
        altered = self.directory / "altered.json"
        altered.write_bytes(before + b" ")
        with self.assertRaisesRegex(batch.BatchError, "Ground Truth"):
            batch.load_questions(altered)
        annotation = json.loads(before.decode("utf-8"))
        annotation["manual_review"]["status"] = "pending"
        altered.write_text(json.dumps(annotation), encoding="utf-8")
        with self.assertRaises(batch.BatchError):
            batch.load_questions(altered)
        self.assertEqual((ROOT / "data/annotations/questions.json").read_bytes(), before)

    def test_v5_batch_does_not_resume_or_overwrite_v3_or_v4_journals(self):
        for legacy_version in (3, 4):
            with self.subTest(legacy_version=legacy_version):
                legacy_settings = {**self.settings, "prompt_version": legacy_version}
                legacy_identity = batch.batch_identity(legacy_settings, self.questions, self.questions_sha)
                old_directory = batch.batch_directory(legacy_settings, legacy_identity)
                old_path = old_directory / "live.json"
                batch.save_journal(old_path, {"identity": legacy_identity, "mode": "live",
                                             "status": "completed", "questions": {}})
                preserved = old_path.read_bytes()
                result = self.run_batch(limit=1, resume=True)
                self.assertNotEqual(Path(result["journal"]).parent, old_directory)
                self.assertEqual(old_path.read_bytes(), preserved)
                journal = json.loads(Path(result["journal"]).read_text(encoding="utf-8"))
                self.assertEqual(journal["questions"]["Q01"]["response_prompt_version"], 5)
                self.assertFalse(journal["questions"]["Q01"]["reused"])
                self.factory.assert_not_called()

    def test_dry_run_twenty_questions_one_model_no_gemini_no_answers(self):
        result = self.run_batch(limit=20)
        self.assertEqual(result["status"], "prepared")
        self.factory.assert_not_called()
        self.open_mock.assert_called_once()
        self.assertEqual(self.retriever.search.call_count, 20)
        for call in self.retriever.search.call_args_list:
            self.assertEqual(call.kwargs, {"k": 3})
        journal = json.loads(Path(result["journal"]).read_text(encoding="utf-8"))
        self.assertEqual(len(journal["questions"]), 20)
        for entry in journal["questions"].values():
            record = json.loads(Path(entry["response_file"]).read_text(encoding="utf-8"))
            self.assertIsNone(record["answer"])
            self.assertIsNone(record["usage"])
            self.assertFalse(entry["api_called_now"])
            payload = json.loads(record["messages"][1]["content"])
            self.assertEqual(set(payload), {"question", "passages_sources"})
        self.assertFalse(list(self.directory.glob("*.response.json")))

    def test_live_saves_each_response_before_next_question_and_reuses_one_model(self):
        original = self.client.models.generate_content.return_value
        calls = []

        def complete(**kwargs):
            self.assertEqual(len(list(self.directory.glob("*.response.json"))), len(calls))
            calls.append(kwargs)
            return original

        self.client.models.generate_content.side_effect = complete
        result = self.run_batch(live=True, limit=3)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(calls), 3)
        self.open_mock.assert_called_once()
        records = batch.load_saved_results(self.settings)
        self.assertEqual([r["question_id"] for r in records], ["Q01", "Q02", "Q03"])
        record = records[0]["record"]
        for key in ("answer", "sources", "cited_source_ids", "model_requested", "parameters",
                    "generation_seconds", "retrieval_seconds", "usage"):
            self.assertIsNotNone(record[key])
        for call, question in zip(calls, self.questions):
            self.assertEqual(json.loads(call["contents"])["question"], question["question"])
            self.assertNotIn("reference_answer", json.dumps(call["config"]) + call["contents"])

    def test_resume_extends_limit_without_repeating_success_or_loading_model(self):
        result = self.run_batch(live=True, limit=2)
        preserved = {p: p.read_bytes() for p in self.directory.glob("*.response.json")}
        with self.assertRaises(batch.BatchError):
            self.run_batch(live=True, limit=2)
        self.run_batch(live=True, limit=3, resume=True)
        self.assertEqual(self.factory.call_count, 3)
        for path, content in preserved.items():
            self.assertEqual(path.read_bytes(), content)
        self.engine.retriever = None
        self.open_mock.reset_mock()
        self.run_batch(live=True, limit=3, resume=True)
        self.open_mock.assert_not_called()
        self.assertEqual(self.factory.call_count, 3)
        self.assertEqual(batch.load_saved_results(self.settings)[0]["record"]["question"], self.questions[0]["question"])
        self.assertTrue(Path(result["human_review"]).exists())

    def test_success_survives_missing_journal_entry(self):
        result = self.run_batch(live=True, limit=1)
        path = Path(result["journal"])
        journal = json.loads(path.read_text(encoding="utf-8"))
        journal["questions"] = {}
        batch.save_journal(path, journal)
        self.run_batch(live=True, limit=1, resume=True)
        self.assertEqual(self.factory.call_count, 1)

    def test_shared_real_limiter_retries_429_then_resume_preserves_answers(self):
        clock = [1_000_000.0]
        def sleep(seconds):
            clock[0] += seconds
        limiter = RateLimiter(self.directory / "rate_limit_state.json", load_policy(),
                              clock=lambda: clock[0], sleep=sleep)
        error = RuntimeError(self.secret)
        error.status_code = 429
        error.details = {"error": {"message": "Tokens per minute (TPM) exceeded"}}
        error.response = SimpleNamespace(headers={"retry-after": "45", "Authorization": self.secret})
        response = self.client.models.generate_content.return_value
        self.client.models.generate_content.side_effect = [error, response, response, response]
        with patch("src.generation.get_rate_limiter", return_value=limiter):
            result = self.run_batch(live=True, limit=3)
            self.assertEqual(result["status"], "completed")
            records = batch.load_saved_results(self.settings)
            self.assertEqual(records[0]["record"]["rate_limit"]["attempts"], 2)
            self.assertEqual(records[0]["record"]["rate_limit"]["wait_seconds"], 45)
            self.assertEqual(self.client.models.generate_content.call_count, 4)
            files = {p: p.read_bytes() for p in self.directory.glob("*.response.json")}
            self.assertEqual(len(files), 3)
            state = limiter.path.read_bytes()
            self.run_batch(live=True, limit=3, resume=True)
            self.assertEqual(self.client.models.generate_content.call_count, 4)
            self.assertEqual(limiter.path.read_bytes(), state)
            for path, content in files.items():
                self.assertEqual(path.read_bytes(), content)
            self.assertNotIn(self.secret, limiter.path.read_text(encoding="utf-8"))

    def test_cached_other_provider_is_rejected_without_api(self):
        result = self.run_batch(live=True, limit=1)
        path = next(self.directory.glob("*.response.json"))
        record = json.loads(path.read_text(encoding="utf-8"))
        record["provider"] = "archived-provider"
        record.pop("record_sha256")
        record["record_sha256"] = sha256(canonical(record)).hexdigest()
        path.write_text(json.dumps(record), encoding="utf-8")
        self.factory.reset_mock()
        resumed = self.run_batch(live=True, limit=1, resume=True)
        self.assertEqual(resumed["error_code"], "cache")
        self.factory.assert_not_called()

    def test_interrupted_journal_write_preserves_saved_response(self):
        original = batch.save_journal
        calls = []

        def save(path, journal):
            calls.append(None)
            if len(calls) == 2:
                raise OSError("Synthetic interrupted journal write")
            original(path, journal)

        with patch.object(batch, "save_journal", side_effect=save):
            result = self.run_batch(live=True, limit=2)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(len(list(self.directory.glob("*.response.json"))), 1)
        self.run_batch(live=True, limit=2, resume=True)
        self.assertEqual(self.factory.call_count, 2)

    def test_twenty_simulated_successes_match_questions_and_never_score(self):
        result = self.run_batch(live=True, limit=20)
        self.assertEqual(result["selected"], 20)
        self.assertEqual(len(list(self.directory.glob("*.response.json"))), 20)
        self.assertEqual(self.factory.call_count, 20)
        rows = batch.load_saved_results(self.settings)
        self.assertEqual([row["record"]["question"] for row in rows],
                         [q["question"] for q in self.questions])
        review = list(csv.DictReader(io.StringIO(Path(result["human_review"]).read_text(encoding="utf-8"))))
        self.assertTrue(all(row[field] == "" for row in review for field in batch.DIMENSIONS))
        self.open_mock.assert_called_once()

    def test_errors_stop_safely_and_explicit_resume_retries_failed_only(self):
        quota = RuntimeError(self.secret)
        quota.status_code = 429
        normal = self.client.models.generate_content.return_value
        self.client.models.generate_content.side_effect = [normal, quota]
        result = self.run_batch(live=True, limit=3)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["error_code"], "rate_limit_unknown")
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(len(list(self.directory.glob("*.response.json"))), 1)
        self.assertNotIn(self.secret, Path(result["journal"]).read_text(encoding="utf-8"))
        self.client.models.generate_content.side_effect = None
        self.run_batch(live=True, limit=3, resume=True)
        self.assertEqual(self.factory.call_count, 4)

    def test_timeout_authentication_network_and_unexpected_errors_are_redacted(self):
        for code in ("timeout", "authentication", "api", "local"):
            with self.subTest(code=code):
                engine = Mock()
                engine.run.side_effect = GenerationError(code) if code != "local" else RuntimeError(self.secret)
                result = batch.run_batch(self.settings, live=True, limit=1, resume=True, generator=engine)
                self.assertEqual(result["error_code"], code)
                journal = Path(result["journal"]).read_text(encoding="utf-8")
                self.assertNotIn(self.secret, journal)
                self.assertNotIn("Authorization", journal)
                engine.run.assert_called_once()

    def test_preview_is_not_success_and_dry_run_can_read_success_without_api(self):
        self.run_batch(limit=1)
        self.run_batch(live=True, limit=1)
        self.assertEqual(self.factory.call_count, 1)
        result = self.run_batch(limit=1, resume=True)
        self.assertEqual(result["status"], "prepared")
        self.assertEqual(self.factory.call_count, 1)
        entry = json.loads(Path(result["journal"]).read_text(encoding="utf-8"))["questions"]["Q01"]
        self.assertTrue(entry["reused"])
        self.assertFalse(entry["api_called_now"])

    def test_corrupt_cache_or_journal_never_triggers_paid_retry(self):
        result = self.run_batch(live=True, limit=1)
        response = next(self.directory.glob("*.response.json"))
        response.write_text("{}", encoding="utf-8")
        resumed = self.run_batch(live=True, limit=1, resume=True)
        self.assertEqual(resumed["error_code"], "cache")
        self.assertEqual(self.factory.call_count, 1)
        path = Path(result["journal"])
        journal = json.loads(path.read_text(encoding="utf-8"))
        journal["status"] = "tampered"
        path.write_text(json.dumps(journal), encoding="utf-8")
        with self.assertRaises(batch.BatchError):
            self.run_batch(live=True, limit=1, resume=True)
        self.assertEqual(self.factory.call_count, 1)

    def test_preparation_grid_is_blank_preserves_human_scores_and_uses_no_model(self):
        batch.prepare_files(self.directory)
        path = self.directory / "human_review.csv"
        rows = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
        self.assertEqual(len(rows), 20)
        for row in rows:
            for field in batch.DIMENSIONS:
                self.assertEqual(row[field], "")
        rows[0]["correction"] = "1"
        rows[0]["comments"] = "Note humaine de fixture"
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=batch.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        path.write_text(stream.getvalue(), encoding="utf-8", newline="")
        before = path.read_bytes()
        batch.prepare_files(self.directory)
        self.assertEqual(path.read_bytes(), before)
        self.open_mock.assert_not_called()
        self.factory.assert_not_called()
        rubric = json.loads((ROOT / "configs/generation_review.json").read_text(encoding="utf-8"))
        self.assertEqual(set(rubric["criteria"]), set(batch.DIMENSIONS))
        for scale in rubric["criteria"].values():
            self.assertEqual(set(scale), {"0", "1", "2"})

    def test_limit_invalid_and_explicit_mode_required(self):
        for limit in (0, -1, 21, True, 1.5, "2"):
            with self.assertRaises(batch.BatchError):
                self.run_batch(limit=limit)
        for args in ([], ["--live", "--dry-run"], ["--dry-run", "--unknown", self.secret]):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit):
                batch.main(args)
            self.assertNotIn(self.secret, err.getvalue())
        self.factory.assert_not_called()

    def test_cli_passes_modes_and_never_prints_raw_errors(self):
        out, err = io.StringIO(), io.StringIO()
        with patch.object(batch, "run_batch", return_value={"status": "prepared"}) as run:
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(batch.main(["--dry-run", "--limit", "2", "--resume"]), 0)
            self.assertEqual(run.call_args.kwargs, {"live": False, "limit": 2, "resume": True})
        with patch.object(batch, "run_batch", side_effect=RuntimeError(self.secret)):
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(batch.main(["--live"]), 1)
        self.assertNotIn(self.secret, out.getvalue() + err.getvalue())
        with self.assertRaises(GenerationError):
            batch.write_json(self.directory / "leak.json", {"value": self.secret})
        self.assertFalse((self.directory / "leak.json").exists())
        for path in self.directory.rglob("*"):
            if path.is_file():
                self.assertNotIn(self.secret, path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
