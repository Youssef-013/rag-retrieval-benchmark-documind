"""Phase 8.1 tests: synthetic passages, simulated Gemini and network blocked."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
import ast
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from src.generation import (
    ROOT, INSUFFICIENT, GenerationError, Generator, build_messages, canonical,
    citation_ids, compute_identity, load_record, load_settings, main,
    open_retriever, prepare_sources, save_record, make_client, validate_settings,
)


class GenerationTests(unittest.TestCase):
    def setUp(self):
        # This is a deliberately invalid test credential, never a real Gemini key.
        self.secret = "UNIT_TEST_ONLY_NOT_A_REAL_CREDENTIAL"
        self.environment = patch.dict(os.environ, {"GEMINI_API_KEY": self.secret}, clear=True)
        self.environment.start()
        loader = patch("src.generation.load_environment")
        loader.start()
        self.addCleanup(loader.stop)
        self.addCleanup(self.environment.stop)
        for target in ("socket.socket.connect", "socket.create_connection"):
            guard = patch(target, side_effect=AssertionError("Network forbidden in unit tests"))
            guard.start()
            self.addCleanup(guard.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.settings = load_settings()
        self.settings["cache_dir"] = str(self.directory / "responses")
        self.passages = []
        for i in range(1, 4):
            text = f"Passage synthétique {i}, uniquement pour les tests."
            self.passages.append({"rank": i, "score": 0.9 - i / 10, "id": f"fixture-{i}",
                                  "document_id": i, "text": text, "start_char": 10,
                                  "end_char": 10 + len(text),
                                  "source": {"title": f"Source de test {i}", "url": f"https://example.invalid/{i}",
                                             "revision": {"id": 100 + i}, "license": {"name": "test"},
                                             "attribution": {"text": "Synthetic fixture"}}})
        self.retriever = Mock()
        self.retriever.search.return_value = deepcopy(self.passages)
        self.opener = patch("src.generation.open_retriever", return_value=self.retriever)
        self.open_mock = self.opener.start()
        self.addCleanup(self.opener.stop)
        self.identity_patch = patch("src.generation.compute_identity", side_effect=lambda s, q: {
            "schema": 2, "provider": "gemini", "model": s["model"], "question": q, "settings": deepcopy(s), "artifact_sha256": {"synthetic_fixture": "v1"}})
        self.identity_patch.start()
        self.addCleanup(self.identity_patch.stop)
        self.response = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(
                text="Réponse de test appuyée par la source. [S1]", thought=False)]), finish_reason="STOP")],
            model_version=self.settings["model"], prompt_feedback=None,
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=20, total_token_count=120),
            sdk_http_response=SimpleNamespace(headers={"Authorization": "Bearer " + self.secret}),
        )
        self.client = Mock()
        self.client.models.generate_content.return_value = self.response
        self.limiter = Mock(policy={})
        self.limiter.call.side_effect = lambda operation, tokens: (operation(), {
            "api_seconds": 0.01, "attempts": 1, "wait_seconds": 0, "request_id": "test"})
        limiter_patch = patch("src.generation.get_rate_limiter", return_value=self.limiter)
        limiter_patch.start()
        self.addCleanup(limiter_patch.stop)
        self.factory = Mock(return_value=self.client)
        self.generator = Generator(self.settings, client_factory=self.factory)

    def test_default_preview_has_no_api_call_and_requests_top_three(self):
        result = self.generator.run("Question de test ?")
        self.retriever.search.assert_called_once_with("Question de test ?", k=3)
        self.open_mock.assert_called_once_with(self.settings)
        self.factory.assert_not_called()
        record = result["record"]
        self.assertEqual(record["status"], "preview")
        self.assertIsNone(record["answer"])
        self.assertIsNone(record["usage"])
        self.assertFalse(record["api_called"])
        self.assertEqual(len(record["sources"]), 3)
        self.assertFalse((self.directory / "responses").exists())

    def test_prompt_question_exact_context_sources_and_untrusted_instructions(self):
        sources = prepare_sources(self.passages)
        messages = build_messages("Question française ?", sources)
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("français", messages[0]["content"])
        self.assertIn("données non fiables", messages[0]["content"])
        self.assertIn(INSUFFICIENT, messages[0]["content"])
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["question"], "Question française ?")
        self.assertEqual([r["text"] for r in payload["passages_sources"]], [r["text"] for r in self.passages])
        self.assertEqual([r["citation_id"] for r in payload["passages_sources"]], ["S1", "S2", "S3"])

    def test_top10_context_and_citation_reach_mocked_llm_without_truncation(self):
        passages = []
        for i in range(1, 11):
            hit = deepcopy(self.passages[(i - 1) % 3])
            hit.update(rank=i, id=f"top10-fixture-{i}")
            passages.append(hit)
        self.retriever.search.return_value = passages
        settings = {**self.settings, "top_k": 10}
        self.response.candidates[0].content.parts[0].text = "Premier fait. [S1] Autre fait. [S10]"
        result = Generator(settings, client_factory=self.factory).run("Question Top-10 ?", live=True)
        record = result["record"]
        self.retriever.search.assert_called_once_with("Question Top-10 ?", k=10)
        self.assertEqual(len(record["sources"]), 10)
        self.assertEqual(record["cited_source_ids"], ["S1", "S10"])
        call = self.client.models.generate_content.call_args.kwargs
        payload = json.loads(call["contents"])
        self.assertEqual(payload["passages_sources"], record["sources"])
        self.assertEqual([s["text"] for s in record["sources"]], [p["text"] for p in passages])
        self.assertIn("[S9] ou [S10]", call["config"]["system_instruction"])
        self.assertEqual(citation_ids("Fait. [S10] [S2]", record["sources"]), ["S2", "S10"])
        with self.assertRaises(GenerationError):
            citation_ids("Fait. [S11]", record["sources"])

    def test_top3_and_top10_propagate_to_real_synthetic_faiss_index(self):
        import numpy as np
        from src.retrieval import Retriever, make_index
        vectors = np.eye(10, dtype=np.float32)
        chunks = [{"id": f"synthetic-{i}", "document_id": i, "text": "Fixture",
                   "start_char": 0, "end_char": 7,
                   "source_metadata": {"title": "Synthetic", "url": "https://example.invalid"}}
                  for i in range(10)]
        index, _ = make_index(vectors)  # Only a new synthetic in-memory test index.
        for k in (3, 10):
            with self.subTest(k=k):
                encoder = Mock()
                encoder.encode.return_value = vectors[:1]
                retriever = Retriever(index, chunks, {"dimension": 10},
                                      {"models": {"e5": {"query_prefix": "query: "}}}, "e5", encoder)
                self.open_mock.return_value = retriever
                record = Generator({**self.settings, "top_k": k}, client_factory=self.factory).run("Question ?")["record"]
                self.assertEqual(len(record["sources"]), k)
                self.assertEqual([s["citation_id"] for s in record["sources"]], [f"S{i}" for i in range(1, k+1)])
        self.factory.assert_not_called()

    def test_top10_allows_fewer_available_passages_and_checks_configured_limit(self):
        settings = {**self.settings, "top_k": 10}
        record = Generator(settings, client_factory=self.factory).run("Petit index ?")["record"]
        self.retriever.search.assert_called_once_with("Petit index ?", k=10)
        self.assertEqual(len(record["sources"]), 3)
        self.assertIn("Le format exact est [S1], [S2] ou [S3],", record["messages"][0]["content"])
        for k in (0, 5, 11, True, 10.0):
            with self.assertRaises(GenerationError):
                prepare_sources(self.passages, top_k=k)
        self.factory.assert_not_called()

    def test_v5_prompt_combines_evidence_without_external_knowledge(self):
        record = self.generator.run("Comparer les principes A et B ?")["record"]
        system = record["messages"][0]["content"]
        for instruction in ("chaque composante de la question séparément",
                            "combiner les informations provenant de plusieurs sources",
                            "un seul passage n'a pas besoin de contenir toute la réponse",
                            "Si toutes les informations indispensables sont présentes",
                            "avec les citations correspondantes",
                            "une explication, un exemple ou une limitation",
                            "une information indispensable est réellement absente",
                            "Ne complète jamais une information manquante avec des connaissances externes"):
            self.assertIn(instruction, system)
        self.assertEqual(record["identity"]["settings"]["prompt_version"], 5)
        self.factory.assert_not_called()

    def test_complementary_sources_prompt_and_cited_response_with_mock_client(self):
        self.response.candidates[0].content.parts[0].text = "Premier principe. [S2] Second principe. [S3]"
        record = self.generator.run("Comparer les deux principes ?", live=True)["record"]
        system = self.client.models.generate_content.call_args.kwargs["config"]["system_instruction"]
        self.assertIn("informations complémentaires nécessaires à la réponse", system)
        self.assertIn("combine-les explicitement et cite chaque affirmation", system)
        self.assertIn("ne t'abstiens pas au seul motif", system)
        self.assertIn("informations sont réparties entre plusieurs passages", system)
        self.assertEqual(record["status"], "generated")
        self.assertEqual(record["cited_source_ids"], ["S2", "S3"])
        self.retriever.search.assert_called_once_with("Comparer les deux principes ?", k=3)

    def test_only_integer_prompt_version_five_can_generate(self):
        self.assertEqual(validate_settings(self.settings)["prompt_version"], 5)
        for value in (3, 4, 6, 5.0, True, "5", None):
            with self.subTest(value=value), self.assertRaises(GenerationError) as caught:
                validate_settings({**self.settings, "prompt_version": value})
            self.assertEqual(caught.exception.code, "configuration")

    def test_v3_and_v4_responses_are_preserved_and_never_reused_as_v5(self):
        for legacy_version in (3, 4):
            with self.subTest(legacy_version=legacy_version):
                question = "Question identique entre versions ?"
                legacy = deepcopy(self.generator.run(question)["record"])
                legacy["identity"]["settings"]["prompt_version"] = legacy_version
                legacy["messages"][0]["content"] = "Prompt historique synthétique réservé au test."
                legacy.update(mode="live", api_called=True, status="generated",
                              answer="Ancienne réponse synthétique. [S1]", cited_source_ids=["S1"],
                              model_returned=self.settings["model"])
                legacy.pop("record_sha256")
                legacy["record_sha256"] = sha256(canonical(legacy)).hexdigest()
                old_path = self.directory / "responses" / (sha256(canonical(legacy["identity"])).hexdigest() + ".response.json")
                save_record(old_path, legacy)
                preserved = old_path.read_bytes()
                current = Generator(self.settings, client_factory=self.factory).run(question)
                self.assertFalse(current["reused"])
                self.assertEqual(current["record"]["status"], "preview")
                self.assertNotEqual(sha256(canonical(current["record"]["identity"])).hexdigest(), old_path.name.split(".")[0])
                with self.assertRaises(GenerationError) as caught:
                    load_record(old_path, current["record"]["identity"])
                self.assertEqual(caught.exception.code, "cache")
                self.assertEqual(load_record(old_path, legacy["identity"]), legacy)
                self.assertEqual(old_path.read_bytes(), preserved)
                self.factory.assert_not_called()

    def test_live_uses_requested_model_parameters_and_safe_saved_fields(self):
        result = self.generator.run("Question de test ?", live=True)
        record = result["record"]
        self.assertTrue(record["api_called"])
        self.assertEqual(record["cited_source_ids"], ["S1"])
        self.assertEqual(record["usage"], {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120})
        self.assertGreaterEqual(record["generation_seconds"], 0)
        self.assertGreaterEqual(record["retrieval_seconds"], 0)
        self.factory.assert_called_once_with(api_key=self.secret, timeout_seconds=60.0)
        call = self.client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], "gemini-3.5-flash-lite")
        self.assertEqual(call["config"]["tools"], [])
        self.assertTrue(call["config"]["automatic_function_calling"]["disable"])
        self.assertEqual(call["config"]["max_output_tokens"], 2048)
        self.client.close.assert_called_once()
        raw = Path(result["cache_path"]).read_text(encoding="utf-8")
        for forbidden in (self.secret, "Authorization", "headers", "reasoning_content"):
            self.assertNotIn(forbidden, raw)
        self.assertEqual(load_record(result["cache_path"], record["identity"]), record)

    def test_cache_reuse_skips_model_retrieval_and_api_without_live(self):
        first = self.generator.run("Même question ?", live=True)
        self.open_mock.reset_mock()
        self.retriever.reset_mock()
        self.factory.reset_mock()
        second = Generator(self.settings, client_factory=self.factory).run("Même question ?")
        self.assertTrue(second["reused"])
        self.assertEqual(first["record"], second["record"])
        self.open_mock.assert_not_called()
        self.retriever.search.assert_not_called()
        self.factory.assert_not_called()

    def test_preview_export_never_counts_as_completed_generation(self):
        self.generator.run("Question ?", output=self.directory / "preview.json")
        result = self.generator.run("Question ?", live=True)
        self.assertFalse(result["reused"])
        self.client.models.generate_content.assert_called_once()
        self.assertEqual(json.loads((self.directory / "preview.json").read_text(encoding="utf-8"))["status"], "preview")

    def test_changed_question_or_parameters_require_distinct_saved_entries(self):
        first = self.generator.run("Question A ?", live=True)
        second = self.generator.run("Question B ?", live=True)
        changed = deepcopy(self.settings)
        changed["temperature"] = 0.3
        third = Generator(changed, client_factory=self.factory).run("Question A ?", live=True)
        self.assertEqual(len({r["cache_path"] for r in (first, second, third)}), 3)
        self.assertEqual(self.client.models.generate_content.call_count, 3)

    def test_retriever_instance_and_query_model_can_be_reused(self):
        self.generator.run("Question A ?")
        self.generator.run("Question B ?")
        self.open_mock.assert_called_once()
        self.assertEqual(self.retriever.search.call_count, 2)

    def test_missing_key_is_safe_and_creates_no_response(self):
        os.environ.pop("GEMINI_API_KEY")
        with self.assertRaises(GenerationError) as caught:
            self.generator.run("Question ?", live=True)
        self.assertEqual(caught.exception.code, "missing_key")
        self.factory.assert_not_called()
        self.assertFalse((self.directory / "responses").exists())

    def test_empty_context_returns_local_insufficiency_without_api_or_key(self):
        self.retriever.search.return_value = []
        os.environ.pop("GEMINI_API_KEY")
        record = self.generator.run("Question ?", live=True)["record"]
        self.assertEqual(record["answer"], INSUFFICIENT)
        self.assertEqual(record["status"], "insufficient_context")
        self.assertFalse(record["api_called"])
        self.assertEqual(record["cited_source_ids"], [])
        self.factory.assert_not_called()

    def test_llm_can_explicitly_report_insufficient_nonempty_context(self):
        self.response.candidates[0].content.parts[0].text = INSUFFICIENT
        record = self.generator.run("Question ?", live=True)["record"]
        self.assertEqual(record["status"], "insufficient_context")
        self.assertEqual(record["cited_source_ids"], [])

    def test_citations_valid_unknown_missing_and_multiple_sources(self):
        sources = prepare_sources(self.passages)
        self.assertEqual(citation_ids("Fait [S3] puis [S1] et [S1].", sources), ["S1", "S3"])
        for answer in ("Sans citation.", "Invention [S4].", "Mixte [S1] [S99]."):
            self.response.candidates[0].content.parts[0].text = answer
            with self.subTest(answer=answer), self.assertRaises(GenerationError) as caught:
                self.generator.run(answer, live=True)
            self.assertEqual(caught.exception.code, "citations")
        self.assertFalse((self.directory / "responses").exists())

    def test_valid_citation_is_exact_and_available(self):
        self.assertEqual(citation_ids("Le fait est soutenu. [S1]", prepare_sources(self.passages)), ["S1"])

    def test_nonexistent_citation_is_rejected_even_with_valid_citation(self):
        with self.assertRaises(GenerationError) as caught:
            citation_ids("Fait. [S1] [S4]", prepare_sources(self.passages))
        self.assertEqual(caught.exception.code, "citations")

    def test_missing_and_alternative_citation_formats_are_rejected(self):
        for answer in ("Fait sans citation.", "Fait [1].", "Fait (Source 1).", "Fait [s1].",
                       "Fait [S 1].", "Fait [S1, S2]."):
            with self.subTest(answer=answer), self.assertRaises(GenerationError) as caught:
                citation_ids(answer, prepare_sources(self.passages))
            self.assertEqual(caught.exception.code, "citations")

    def test_multiple_citations_are_deduplicated_in_source_order(self):
        self.assertEqual(citation_ids("Fait. [S3] [S1] Autre fait. [S3] [S2]",
                                      prepare_sources(self.passages)), ["S1", "S2", "S3"])

    def test_insufficient_is_the_only_citation_free_exception(self):
        self.assertEqual(citation_ids(INSUFFICIENT, prepare_sources(self.passages)), [])
        self.assertEqual(citation_ids(INSUFFICIENT, []), [])
        with self.assertRaises(GenerationError):
            citation_ids(INSUFFICIENT + " Je ne sais pas.", prepare_sources(self.passages))

    def test_prompt_explicit_citation_rules_available_labels_and_concrete_example(self):
        for count in (0, 1, 3):
            sources = prepare_sources(self.passages[:count])
            system = build_messages("Question ?", sources)[0]["content"]
            self.assertIn("Chaque affirmation factuelle", system)
            self.assertIn("immédiatement", system)
            self.assertIn("format exact", system)
            self.assertIn("[1], (Source 1)", system)
            self.assertIn("identifiant absent", system)
            available = ", ".join(f"[S{i}]" for i in range(1, count + 1)) or "aucun"
            self.assertIn("disponibles exclusivement : " + available + ".", system)
            if count:
                self.assertIn("Le dispositif utilise deux capteurs. [S1]", system)
                self.assertIn("fait fictif à ne pas reprendre", system)

    def test_empty_truncated_or_malformed_response_not_saved(self):
        for content, finish in (("", "STOP"), (None, "STOP"), ("Début [S1]", "MAX_TOKENS")):
            self.response.candidates[0].content.parts[0].text = content
            self.response.candidates[0].finish_reason = finish
            with self.assertRaises(GenerationError) as caught:
                self.generator.run("Question ?", live=True)
            self.assertEqual(caught.exception.code, "response")
        self.assertFalse((self.directory / "responses").exists())

    def test_optional_usage_is_null_when_unavailable(self):
        self.response.usage_metadata = None
        record = self.generator.run("Question ?", live=True)["record"]
        self.assertIsNone(record["usage"])

    def test_client_uses_explicit_key_developer_api_and_no_sdk_retries(self):
        with patch("google.genai.Client") as factory:
            client = make_client(api_key=self.secret, timeout_seconds=60)
        factory.assert_called_once_with(api_key=self.secret, vertexai=False, http_options={
            "api_version": "v1beta", "timeout": 60000, "retry_options": {"attempts": 1}})
        self.assertIs(client, factory.return_value)

    def test_blocked_and_thought_only_responses_are_never_saved(self):
        self.response.prompt_feedback = SimpleNamespace(block_reason="SAFETY")
        with self.assertRaises(GenerationError) as caught:
            self.generator.run("Question bloquée ?", live=True)
        self.assertEqual(caught.exception.code, "response")
        self.response.prompt_feedback = None
        self.response.candidates[0].content.parts[0].thought = True
        with self.assertRaises(GenerationError):
            self.generator.run("Question raisonnement seul ?", live=True)
        self.assertFalse(list(self.directory.rglob("*.response.json")))

    def test_sdk_generate_content_uses_offline_transport_and_safe_fields(self):
        import httpx
        from google import genai
        requests = []
        def transport(request):
            requests.append(request)
            return httpx.Response(200, json={
                "candidates": [{"content": {"role": "model", "parts": [{"text": "Réponse simulée. [S1]"}]},
                                "finishReason": "STOP"}],
                "modelVersion": self.settings["model"],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20}})
        def factory(**kwargs):
            return genai.Client(api_key=kwargs["api_key"], vertexai=False, http_options={
                "retry_options": {"attempts": 1},
                "httpx_client": httpx.Client(transport=httpx.MockTransport(transport))})
        result = Generator(self.settings, client_factory=factory).run("Question SDK ?", live=True)
        self.assertEqual(len(requests), 1)
        self.assertEqual(result["record"]["provider"], "gemini")
        self.assertEqual(result["record"]["usage"]["total_tokens"], 20)
        self.assertNotIn(self.secret, Path(result["cache_path"]).read_text(encoding="utf-8"))

    def test_provider_configuration_dependency_and_identity_are_gemini_only(self):
        self.assertEqual(self.settings["provider"], "gemini")
        self.assertEqual(self.settings["tier"], "free")
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("google-genai==1.75.0", requirements)
        dependencies = {line.split("==")[0] for line in requirements.splitlines()
                        if line.strip() and not line.startswith("#")}
        self.assertEqual(dependencies - {"torch", "sentence-transformers", "numpy", "faiss-cpu"},
                         {"google-genai"})
        tree = ast.parse((ROOT / "src/generation.py").read_text(encoding="utf-8"))
        import sys
        imports = {node.module.split(".")[0] for node in ast.walk(tree)
                   if isinstance(node, ast.ImportFrom) and node.module}
        imports.update(alias.name.split(".")[0] for node in ast.walk(tree)
                       if isinstance(node, ast.Import) for alias in node.names)
        self.assertLessEqual(imports - sys.stdlib_module_names, {"src", "google"})
        for changes in ({"provider": "archived-provider"}, {"tier": "paid"}):
            from src.generation import validate_settings
            with self.assertRaises(GenerationError):
                validate_settings({**self.settings, **changes})

    def test_api_errors_quotas_timeout_never_echo_raw_error_or_headers(self):
        for status, code in ((401, "authentication"), (403, "authentication"), (429, "rate_limit_unknown"), (500, "api")):
            error = RuntimeError("Authorization: Bearer " + self.secret)
            error.status_code = status
            self.client.models.generate_content.side_effect = error
            with self.subTest(status=status), self.assertRaises(GenerationError) as caught:
                self.generator.run("Question ?", live=True)
            self.assertEqual(caught.exception.code, code)
            self.assertNotIn(self.secret, str(caught.exception))
            self.assertNotIn("Authorization", str(caught.exception))
        self.client.models.generate_content.side_effect = TimeoutError(self.secret)
        with self.assertRaises(GenerationError) as caught:
            self.generator.run("Question ?", live=True)
        self.assertEqual(caught.exception.code, "timeout")
        self.assertFalse((self.directory / "responses").exists())

    def test_key_in_question_context_or_response_is_rejected(self):
        with self.assertRaises(GenerationError):
            self.generator.run("Question " + self.secret)
        self.retriever.search.return_value[0]["source"]["title"] = self.secret
        with self.assertRaises(GenerationError):
            self.generator.run("Question ?")
        self.retriever.search.return_value = deepcopy(self.passages)
        self.response.candidates[0].content.parts[0].text = "Réponse [S1] " + self.secret
        with self.assertRaises(GenerationError) as caught:
            self.generator.run("Question ?", live=True)
        self.assertEqual(caught.exception.code, "secret")
        self.assertFalse((self.directory / "responses").exists())

    def test_invalid_questions_and_context_positions(self):
        for question in (None, "", "  "):
            with self.assertRaises(GenerationError):
                self.generator.run(question)
        for changes in ({"end_char": 1}, {"rank": 3}, {"text": ""}):
            passages = deepcopy(self.passages)
            passages[0].update(changes)
            with self.assertRaises(GenerationError):
                prepare_sources(passages)
        with self.assertRaises(GenerationError):
            prepare_sources(self.passages + self.passages[:1])

    def test_cache_tampering_and_existing_output_are_not_overwritten(self):
        result = self.generator.run("Question ?", live=True)
        path = Path(result["cache_path"])
        modified = json.loads(path.read_text(encoding="utf-8"))
        modified["answer"] = "Autre réponse [S1]"
        path.write_text(json.dumps(modified), encoding="utf-8")
        self.factory.reset_mock()
        with self.assertRaises(GenerationError) as caught:
            self.generator.run("Question ?", live=True)
        self.assertEqual(caught.exception.code, "cache")
        self.factory.assert_not_called()
        output = self.directory / "existing.json"
        output.write_text("existing", encoding="utf-8")
        with self.assertRaises(GenerationError):
            save_record(output, result["record"])
        self.assertEqual(output.read_text(encoding="utf-8"), "existing")

    def test_existing_output_is_rejected_before_retrieval_or_charge(self):
        output = self.directory / "existing.json"
        output.write_text("existing", encoding="utf-8")
        with self.assertRaises(GenerationError) as caught:
            self.generator.run("Question ?", live=True, output=output)
        self.assertEqual(caught.exception.code, "output")
        self.open_mock.assert_not_called()
        self.factory.assert_not_called()

    def test_unknown_key_argument_is_not_echoed_by_cli_parser(self):
        err = io.StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit) as caught:
            main(["--api-key", self.secret])
        self.assertEqual(caught.exception.code, 2)
        self.assertNotIn(self.secret, err.getvalue())

    def test_configuration_rejects_unknown_fields_and_other_retrieval_settings(self):
        for changes in ({"top_k": 5}, {"retrieval_model": "minilm"}, {"chunking_configuration": "W2"},
                        {"api_key": "NOT_A_REAL_KEY"}, {"temperature": float("nan")}, {"timeout_seconds": 0}):
            settings = deepcopy(self.settings)
            settings.update(changes)
            path = self.directory / "settings.json"
            path.write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaises(GenerationError):
                load_settings(path)

    def test_existing_retriever_adapter_selects_e5_s3_without_building_index(self):
        # Import existing module but never open a real index or query model.
        with patch("src.retrieval.load_retrieval_settings", return_value={"fixture": 1}), \
             patch("src.retrieval.Retriever.open", return_value=self.retriever) as opener:
            actual = open_retriever(self.settings)
        self.assertIs(actual, self.retriever)
        opener.assert_called_once_with({"fixture": 1}, model_key="e5", configuration_id="S3")

    def test_w3_configuration_cache_and_top_three_preview_without_api(self):
        settings = load_settings(ROOT / "configs/generation_w3.json")
        self.assertEqual(settings["chunking_configuration"], "W3")
        self.assertEqual(settings["top_k"], 3)
        self.assertEqual(settings["prompt_version"], 5)
        self.assertEqual(settings["model"], self.settings["model"])
        self.assertEqual(settings["cache_dir"], "results/generation/gemini_w3")
        production = load_settings()
        self.assertNotEqual(settings["cache_dir"], production["cache_dir"])
        self.assertEqual(production["chunking_configuration"], "S3")
        self.assertEqual(production["top_k"], 3)
        with self.assertRaises(GenerationError):
            validate_settings({**settings, "top_k": 10})
        settings["cache_dir"] = str(self.directory / "w3")
        record = Generator(settings, client_factory=self.factory).run("Question W3 ?")["record"]
        self.retriever.search.assert_called_once_with("Question W3 ?", k=3)
        self.assertEqual(len(record["sources"]), 3)
        self.assertEqual(record["identity"]["settings"]["chunking_configuration"], "W3")
        self.factory.assert_not_called()

    def test_w3_retriever_adapter_selects_existing_w3_index(self):
        settings = {**self.settings, "chunking_configuration": "W3"}
        with patch("src.retrieval.load_retrieval_settings", return_value={"fixture": 1}), \
             patch("src.retrieval.Retriever.open", return_value=self.retriever) as opener:
            self.assertIs(open_retriever(settings), self.retriever)
        opener.assert_called_once_with({"fixture": 1}, model_key="e5", configuration_id="W3")

    def test_cli_preview_and_errors_are_safe(self):
        out, err = io.StringIO(), io.StringIO()
        with patch("src.generation.Generator", return_value=self.generator), redirect_stdout(out), redirect_stderr(err):
            code = main(["--question", "Question ?", "--show-passages"])
        self.assertEqual(code, 0)
        self.assertIn("Passage synthétique", out.getvalue())
        self.assertIn('"api_called_now": false', out.getvalue())
        self.factory.assert_not_called()
        self.assertNotIn(self.secret, out.getvalue() + err.getvalue())
        self.generator.run = Mock(side_effect=RuntimeError(self.secret))
        out, err = io.StringIO(), io.StringIO()
        with patch("src.generation.Generator", return_value=self.generator), redirect_stdout(out), redirect_stderr(err):
            self.assertEqual(main(["--question", "Question ?", "--live"]), 1)
        self.assertNotIn(self.secret, out.getvalue() + err.getvalue())

    def test_real_artifact_fingerprints_change_without_loading_any_vectors(self):
        retrieval = {name: str(self.directory / name) for name in
                     ("embedding_config", "chunking_config", "corpus", "chunks_dir", "embeddings_dir", "indexes_dir")}
        path = self.directory / "retrieval.json"
        path.write_text(json.dumps(retrieval), encoding="utf-8")
        settings = deepcopy(self.settings)
        settings["retrieval_config"] = str(path)
        artifacts = [Path(retrieval[n]) for n in ("embedding_config", "chunking_config", "corpus")]
        artifacts += [Path(retrieval["chunks_dir"]) / "S3.json", Path(retrieval["embeddings_dir"]) / "e5/run_info.json"]
        artifacts += [Path(retrieval["embeddings_dir"]) / "e5/S3" / n for n in ("metadata.json", "chunk_ids.json", "embeddings.npy")]
        artifacts += [Path(retrieval["indexes_dir"]) / "e5/S3" / n for n in ("metadata.json", "chunk_ids.json", "index.faiss")]
        for artifact in artifacts:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"Synthetic test bytes, not actual vectors or indexes")
        before = compute_identity(settings, "Question ?")
        w3_artifacts = [Path(retrieval["chunks_dir"]) / "W3.json"]
        w3_artifacts += [Path(retrieval[directory]) / "e5/W3" / name
                         for directory, names in (("embeddings_dir", ("metadata.json", "chunk_ids.json", "embeddings.npy")),
                                                  ("indexes_dir", ("metadata.json", "chunk_ids.json", "index.faiss")))
                         for name in names]
        for artifact in w3_artifacts:
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_bytes(b"Independent W3 synthetic fixture")
        w3_settings = {**settings, "chunking_configuration": "W3"}
        w3_before = compute_identity(w3_settings, "Question ?")
        self.assertNotEqual(w3_before["artifact_sha256"]["chunks"], before["artifact_sha256"]["chunks"])
        self.assertNotEqual(w3_before["artifact_sha256"]["index/index.faiss"], before["artifact_sha256"]["index/index.faiss"])
        w3_artifacts[0].write_bytes(b"Changed W3 synthetic chunk file")
        self.assertNotEqual(compute_identity(w3_settings, "Question ?"), w3_before)
        self.assertEqual(compute_identity(settings, "Question ?"), before)
        legacy_identity = compute_identity({**settings, "prompt_version": 3}, "Question ?")
        self.assertNotEqual(sha256(canonical(before)).hexdigest(), sha256(canonical(legacy_identity)).hexdigest())
        artifacts[-1].write_bytes(b"Changed synthetic test bytes")
        after = compute_identity(settings, "Question ?")
        self.assertNotEqual(before["artifact_sha256"], after["artifact_sha256"])

    def test_notebook_reads_saved_evaluation_without_automatic_retrieval_or_api(self):
        notebook = json.loads((ROOT / "notebooks/08_generation.ipynb").read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            self.assertIsInstance(cell["execution_count"], int)
            self.assertGreater(cell["execution_count"], 0)
            self.assertFalse(any(output["output_type"] == "error" for output in cell["outputs"]))
            tree = ast.parse("".join(cell["source"]))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                    self.assertNotIn(name, {"run", "complete", "search", "open_retriever", "Gemini", "Generator"})


if __name__ == "__main__":
    unittest.main()
