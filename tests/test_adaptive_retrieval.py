"""Synthetic MMR/coverage fixtures; no model, corpus encoding or API."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.adaptive_retrieval import compare, describe_selection, save_results, select_mmr


class AdaptiveRetrievalTests(unittest.TestCase):
    def setUp(self):
        self.vectors = np.asarray([[0.8, 0.6], [0.78, np.sqrt(1 - 0.78**2)],
                                   [0.7, -np.sqrt(1 - 0.7**2)]], dtype=np.float32)
        self.hits = [{"id": f"fixture-{i}", "score": float(v[0]), "rank": i+1,
                      "document_id": i, "start_char": 0, "end_char": 10,
                      "text": "0123456789", "source": {"title": f"Fixture {i}"}}
                     for i, v in enumerate(self.vectors)]
        self.lookup = dict(zip([h["id"] for h in self.hits], self.vectors))
        self.references = [{"reference_id": "r1", "document_id": 0, "start_char": 0, "end_char": 20},
                           {"reference_id": "r2", "document_id": 2, "start_char": 0, "end_char": 10}]

    def test_mmr_prefers_complementary_vector_preserves_scores_and_inputs(self):
        original, vectors = deepcopy(self.hits), self.vectors.copy()
        selected = select_mmr(self.hits, self.vectors, k=2)
        self.assertEqual([h["id"] for h in selected], ["fixture-0", "fixture-2"])
        self.assertEqual([h["source_rank"] for h in selected], [1, 3])
        self.assertEqual(selected[1]["score"], self.hits[2]["score"])
        self.assertEqual(self.hits, original)
        np.testing.assert_array_equal(vectors, self.vectors)

    def test_lambda_extremes_determinism_no_duplicates_and_bounded_k(self):
        self.assertEqual([h["id"] for h in select_mmr(self.hits, self.vectors, 3, 1)],
                         [h["id"] for h in self.hits])
        self.assertEqual(select_mmr(self.hits, self.vectors, 2, 0)[1]["id"], "fixture-2")
        selected = select_mmr(self.hits, self.vectors, 20)
        self.assertEqual(len({h["id"] for h in selected}), 3)
        self.assertEqual(selected, select_mmr(self.hits, self.vectors, 20))
        tied = np.tile(self.vectors[0], (3, 1))
        hits = [{**h, "score": 0.8} for h in self.hits]
        self.assertEqual([h["id"] for h in select_mmr(hits, tied)], [h["id"] for h in hits])

    def test_invalid_parameters_vectors_scores_and_ids(self):
        for value in (-0.1, 1.1, float("nan"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                select_mmr(self.hits, self.vectors, lambda_weight=value)
        for k in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                select_mmr(self.hits, self.vectors, k=k)
        for vectors in (self.vectors[:2], self.vectors.astype(np.float64), self.vectors * 2,
                        np.zeros((3, 2), dtype=np.float32), np.ones(3, dtype=np.float32)):
            with self.assertRaises(ValueError):
                select_mmr(self.hits, vectors)
        with self.assertRaises(ValueError):
            select_mmr([self.hits[0]] * 3, self.vectors)
        with self.assertRaises(ValueError):
            select_mmr([{**h, "score": float("nan")} for h in self.hits], self.vectors)

    def test_empty_candidates(self):
        self.assertEqual(select_mmr([], np.empty((0, 2), dtype=np.float32)), [])

    def test_coverage_distinct_documents_references_and_fifty_percent(self):
        stats = describe_selection([self.hits[0], self.hits[2]], self.references, self.lookup)
        self.assertEqual(stats["document_coverage"], 1)
        self.assertEqual(stats["reference_coverage"], 1)
        self.assertEqual(stats["covered_reference_ids"], ["r1", "r2"])
        self.assertEqual(stats["context_characters"], 20)
        below = {**self.hits[0], "end_char": 9}
        stats = describe_selection([below], self.references, self.lookup)
        self.assertEqual(stats["document_coverage"], 0.5)
        self.assertEqual(stats["reference_coverage"], 0)
        repeated = describe_selection([self.hits[0], self.hits[0]], self.references, self.lookup)
        self.assertEqual(repeated["reference_coverage"], 0.5)

    def fixture_comparison(self):
        hits = [{**deepcopy(self.hits[i % 3]), "id": f"item-{i}", "rank": i+1} for i in range(10)]
        lookup = {h["id"]: self.vectors[i % 3] for i, h in enumerate(hits)}
        retriever = Mock()
        retriever.search_vector.return_value = hits
        questions = [{"id": "Q17", "question": "Synthetic question", "references": self.references}]
        records = compare(retriever, questions, self.vectors[:1], lookup)
        retriever.search_vector.assert_called_once()
        self.assertEqual(retriever.search_vector.call_args.kwargs, {"k": 10})
        self.assertEqual([r["strategy"] for r in records], ["top3", "top10", "top10_mmr3"])
        self.assertEqual([len(r["passages"]) for r in records], [3, 10, 3])
        self.assertEqual([h["id"] for h in records[0]["passages"]], [h["id"] for h in hits[:3]])
        self.assertTrue(all("covered_reference_ids" not in h for h in hits))
        return records

    def test_one_search_and_independent_selection_without_ground_truth_input(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            self.fixture_comparison()
        selected = select_mmr(self.hits, self.vectors)
        describe_selection(selected, self.references, self.lookup)
        self.assertEqual(selected, select_mmr(self.hits, self.vectors))

    def test_save_full_passages_idempotence_and_no_overwrite(self):
        payload = {"records": self.fixture_comparison(), "lambda_weight": 0.5}
        with tempfile.TemporaryDirectory() as directory:
            save_results(directory, payload)
            before = {p.name: p.read_bytes() for p in Path(directory).iterdir()}
            save_results(directory, payload)
            self.assertEqual(before, {p.name: p.read_bytes() for p in Path(directory).iterdir()})
            saved = json.loads((Path(directory) / "details.json").read_text(encoding="utf-8"))
            self.assertEqual(saved, payload)
            self.assertIn(self.hits[0]["text"], (Path(directory) / "passages.md").read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                save_results(directory, {**payload, "lambda_weight": 0.6})
            self.assertEqual(before, {p.name: p.read_bytes() for p in Path(directory).iterdir()})


if __name__ == "__main__":
    unittest.main()
