"""Archived generation evaluation; no live API, retrieval or model."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.generation_evaluation import (
    ROOT, OUTPUT, CRITERIA, canonical, verify_record, load_main,
    validate_assessments, read, aggregate, figures,
)


class GenerationEvaluationTests(unittest.TestCase):
    def test_archived_batch_integrity_twenty_questions_and_three_abstentions(self):
        with patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")):
            records, _ = load_main()
        self.assertEqual(len(records), 20)
        self.assertEqual([i["question"]["id"] for i in records], [f"Q{i:02d}" for i in range(1,21)])
        self.assertEqual([i["question"]["id"] for i in records if i["record"]["status"] == "insufficient_context"],
                         ["Q17", "Q18", "Q19"])
        self.assertTrue(all(len(i["record"]["sources"]) == 3 for i in records))

    def test_assisted_scores_are_bound_to_responses_and_not_human_approved(self):
        records, _ = load_main()
        review = read(OUTPUT / "assisted_review.json")
        self.assertEqual(len(validate_assessments(review, records)), 20)
        self.assertEqual(review["human_validation"]["reviewer"], "")
        changed = deepcopy(review)
        changed["human_validation"]["status"] = "approved"
        with self.assertRaises(ValueError):
            validate_assessments(changed, records)
        for field, value in (("response_sha256", "wrong"), ("scores", {c:3 for c in CRITERIA}),
                             ("evidence", [{"source_id":"S1","quote":"invented evidence"}])):
            changed = deepcopy(review)
            changed["reviews"][0][field] = value
            with self.assertRaises(ValueError):
                validate_assessments(changed, records)

    def test_source_and_citation_corruption_rejected_even_with_recomputed_record_hash(self):
        records, _ = load_main()
        chunks = {c["id"]: c for c in read(ROOT / "data/processed/chunks/S3.json")["chunks"]}
        for change in ("text", "citation", "tokens"):
            record = deepcopy(records[0]["record"])
            if change == "text":
                record["sources"][0]["text"] += "fabrication"
                record["messages"][1]["content"] = json.dumps({"question":record["question"],"passages_sources":record["sources"]})
            elif change == "citation":
                record["answer"] += " [S99]"
            else:
                record["usage"]["total_tokens"] = -1
            record["record_sha256"] = sha256(canonical({k:v for k,v in record.items() if k != "record_sha256"})).hexdigest()
            with self.assertRaises(ValueError):
                verify_record(record, chunks)

    def test_na_denominators_missing_usage_and_waits_are_not_fabricated(self):
        row = {"status":"generated", **{c:2 for c in CRITERIA}}
        other = {"status":"insufficient_context", **{c:None for c in CRITERIA}}
        result = aggregate([row, other])
        self.assertEqual(result["exactitude_n"], 1)
        self.assertEqual(result["exactitude_mean"], 2)
        self.assertEqual(result["answer_rate"], 0.5)
        self.assertIsNone(result["thought_tokens_sum"])
        self.assertEqual(result["thought_tokens_n"], 0)

    def test_real_csv_global_category_aggregates_and_token_counts(self):
        import csv
        rows = list(csv.DictReader((OUTPUT / "answer_evaluation.csv").open(encoding="utf-8",newline="")))
        self.assertEqual(len(rows), 20)
        converted = []
        for row in rows:
            numeric = {k:(float(v) if v else None) for k,v in row.items()
                       if k in CRITERIA or k.endswith("_seconds") or k.endswith("_tokens")}
            converted.append({**row, **numeric})
        result = aggregate(converted)
        self.assertEqual(result["total_tokens_sum"], 39813)
        self.assertEqual(result["prompt_tokens_sum"], 38630)
        self.assertEqual(result["completion_tokens_sum"], 1183)
        self.assertEqual(result["fidelite_n"], 17)
        self.assertAlmostEqual(result["completude_mean"], 1.55)
        categories = {r["category"] for r in converted}
        self.assertEqual(len(categories), 4)
        self.assertEqual(sum(aggregate([r for r in converted if r["category"]==c])["total_tokens_sum"] for c in categories), result["total_tokens_sum"])

    def test_figures_generated_from_saved_rows(self):
        import csv
        rows = list(csv.DictReader((OUTPUT / "answer_evaluation.csv").open(encoding="utf-8",newline="")))
        for row in rows:
            for key in list(row):
                if key in CRITERIA or key.endswith("_seconds") or key.endswith("_tokens"):
                    row[key] = float(row[key]) if row[key] else None
        summary = [{"category":"all", **aggregate(rows)}]
        summary += [{"category":c,**aggregate([r for r in rows if r["category"]==c])} for c in dict.fromkeys(r["category"] for r in rows)]
        with tempfile.TemporaryDirectory() as directory:
            names = figures(rows, summary, Path(directory))
            self.assertEqual(len(names), 4)
            for name in names:
                self.assertTrue((Path(directory)/"figures"/name).read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
