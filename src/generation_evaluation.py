"""Exercise 8: audit and aggregate archived answers, never retrieve or generate."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics


ROOT = Path(__file__).resolve().parents[1]
BATCH = "e343a6d1eea005c982045b54966be43fdc7bb84d5b1581f4d51c6cc78077e03a"
OUTPUT = ROOT / "results/exercise8"
CRITERIA = ("exactitude", "completude", "fidelite", "pertinence", "citations", "hallucinations", "concision")
INSUFFICIENT = "Le contexte fourni est insuffisant pour répondre à cette question."


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def verify_record(record, chunks):
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    if record["record_sha256"] != sha256(canonical(body)).hexdigest():
        raise ValueError("Corrupted archived response")
    if record["provider"] != "gemini" or record["mode"] != "live" or not record["api_called"]:
        raise ValueError("A real saved Gemini response is required")
    sources = record["sources"]
    if len(sources) != record["identity"]["settings"]["top_k"]:
        raise ValueError("Actual source count differs from configured K")
    payload = json.loads(record["messages"][1]["content"])
    if payload != {"question": record["question"], "passages_sources": sources}:
        raise ValueError("Saved context differs from transmitted context")
    for i, source in enumerate(sources, 1):
        chunk = chunks[source["chunk_id"]]
        if (source["citation_id"] != f"S{i}" or source["rank"] != i
                or any(source[k] != chunk[k] for k in ("text", "document_id", "start_char", "end_char"))
                or source["source"] != {k: v for k, v in chunk["source_metadata"].items()
                                        if k in ("title", "url", "revision", "license", "attribution")}):
            raise ValueError("Source IDs, positions, text or metadata differ from original chunk")
    labels = set(re.findall(r"\[S\d+\]", record["answer"]))
    available = {"[" + s["citation_id"] + "]" for s in sources}
    expected = [s["citation_id"] for s in sources if "[" + s["citation_id"] + "]" in labels]
    abstention = record["answer"] == INSUFFICIENT
    if (not labels and not abstention) or not labels <= available or expected != record["cited_source_ids"]:
        raise ValueError("Invalid archived citations")
    if record["status"] != ("insufficient_context" if abstention else "generated"):
        raise ValueError("Status differs from answer")
    for field in ("retrieval_seconds", "generation_seconds"):
        if not isinstance(record[field], (float, int)) or not math.isfinite(record[field]) or record[field] < 0:
            raise ValueError("Invalid archived timing")
    for value in (record.get("usage") or {}).values():
        if type(value) is not int or value < 0:
            raise ValueError("Invalid archived token count")
    return record


def load_main(root=ROOT):
    annotations = read(root / "data/annotations/questions.json")
    if annotations["manual_review"]["status"] != "approved":
        raise ValueError("Ground Truth must remain approved")
    journal_path = root / "results/generation/gemini/batches" / BATCH / "live.json"
    journal = read(journal_path)
    if journal["journal_sha256"] != sha256(canonical({k:v for k,v in journal.items() if k != "journal_sha256"})).hexdigest():
        raise ValueError("Corrupted archived journal")
    settings = journal["identity"]["generation_identity"]["settings"]
    if (settings["prompt_version"], settings["retrieval_model"], settings["chunking_configuration"], settings["top_k"]) != (3, "e5", "S3", 3):
        raise ValueError("Pin the main experiment to v3/E5/S3/Top-3")
    if journal["status"] != "completed" or len(journal["questions"]) != 20:
        raise ValueError("A completed 20-question batch is required")
    if file_hash(root / "data/annotations/questions.json") != journal["identity"]["questions_sha256"]:
        raise ValueError("Ground Truth changed")
    chunks = {c["id"]: c for c in read(root / "data/processed/chunks/S3.json")["chunks"]}
    corpus_hash = file_hash(root / "data/processed/corpus.json")
    chunks_hash = file_hash(root / "data/processed/chunks/S3.json")
    records = []
    for question in annotations["questions"]:
        entry = journal["questions"][question["id"]]
        path = Path(entry["response_file"])
        if not path.is_file():
            path = root / "results/generation/gemini" / path.name
        record = verify_record(read(path), chunks)
        if (record["identity"]["artifact_sha256"]["corpus"] != corpus_hash
                or record["identity"]["artifact_sha256"]["chunks"] != chunks_hash):
            raise ValueError("Corpus/chunks differ from the archived experiment")
        if (record["question"] != question["question"] or record["identity"]["settings"] != settings
                or entry["response_sha256"] != record["record_sha256"]
                or entry["status"] != record["status"]):
            raise ValueError("Archived batch/response mismatch")
        records.append({"question": question, "record": record, "path": path})
    return records, journal_path


def validate_assessments(reviews, records):
    if (reviews["evaluation_type"] != "assisted" or reviews["human_validation"]["status"] != "pending"
            or len(reviews["reviews"]) != 20):
        raise ValueError("Keep assisted assessment distinct from pending human validation")
    by_id = {r["question_id"]: r for r in reviews["reviews"]}
    if len(by_id) != 20 or set(by_id) != {r["question"]["id"] for r in records}:
        raise ValueError("Twenty unique assessments are required")
    for item in records:
        question, record = item["question"], item["record"]
        review = by_id[question["id"]]
        if review["response_sha256"] != record["record_sha256"] or set(review["scores"]) != set(CRITERIA):
            raise ValueError("Assessment identity or criteria mismatch")
        if any(value is not None and (type(value) is not int or value not in (0,1,2)) for value in review["scores"].values()):
            raise ValueError("Scores must be 0, 1, 2 or explicitly inapplicable")
        if not review["rationale"] or not review["evidence"]:
            raise ValueError("A reasoned assessment requires evidence")
        sources = {s["citation_id"]: s["text"] for s in record["sources"]}
        if any(e["quote"] not in sources[e["source_id"]] for e in review["evidence"]):
            raise ValueError("Evidence must be an exact quote of the actual context")
    return by_id


def aggregate(rows):
    result = {"questions": len(rows), "generated": sum(r["status"] == "generated" for r in rows),
              "abstentions": sum(r["status"] == "insufficient_context" for r in rows)}
    result["answer_rate"] = result["generated"] / len(rows) if rows else None
    for criterion in CRITERIA:
        values = [r[criterion] for r in rows if r[criterion] is not None]
        result[criterion + "_n"] = len(values)
        result[criterion + "_mean"] = statistics.mean(values) if values else None
    for field in ("retrieval_seconds", "generation_seconds", "wait_seconds", "observed_components_seconds",
                  "prompt_tokens", "completion_tokens", "total_tokens", "thought_tokens"):
        values = [r[field] for r in rows if r.get(field) is not None]
        result[field + "_n"] = len(values)
        result[field + "_sum"] = sum(values) if values else None
        result[field + "_mean"] = statistics.mean(values) if values else None
    return result


def save_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def complementary_inventory(root=ROOT):
    questions = {q["question"]: q["id"] for q in read(root / "data/annotations/questions.json")["questions"]}
    chunks = {}
    rows = []
    for path in sorted((root / "results/generation").rglob("*.response.json")):
        record = read(path)
        settings = record.get("identity",{}).get("settings",{})
        if record.get("provider") != "gemini" or (settings.get("prompt_version") == 3
                and settings.get("chunking_configuration") == "S3" and settings.get("top_k") == 3):
            continue
        configuration = settings["chunking_configuration"]
        if configuration not in chunks:
            chunks[configuration] = {c["id"]: c for c in read(root / f"data/processed/chunks/{configuration}.json")["chunks"]}
        verify_record(record, chunks[configuration])
        rows.append({"question_id": questions.get(record["question"], "outside_reference_set"),
                     "configuration": configuration, "prompt_version": settings["prompt_version"],
                     "configured_k": settings["top_k"], "actual_sources": len(record["sources"]),
                     "status": record["status"], "answer": record["answer"],
                     "generation_seconds": record["generation_seconds"],
                     "total_tokens": (record.get("usage") or {}).get("total_tokens"),
                     "response_file": path.relative_to(root).as_posix(),
                     "response_sha256": record["record_sha256"]})
    return rows


def evaluate(output=OUTPUT):
    records, journal_path = load_main()
    reviews_path = Path(output) / "assisted_review.json"
    reviews = read(reviews_path)
    if reviews["questions_sha256"] != file_hash(ROOT / "data/annotations/questions.json"):
        raise ValueError("Assessment references changed")
    by_id = validate_assessments(reviews, records)
    rows = []
    dossier = []
    for item in records:
        question, record = item["question"], item["record"]
        review = by_id[question["id"]]
        usage = record.get("usage") or {}
        wait = record.get("rate_limit",{}).get("wait_seconds")
        row = {"question_id": question["id"], "category": question["category"], "status": record["status"],
               "evaluation_type": "assisted", "human_validation": "pending", **review["scores"],
               "answer_words": len(record["answer"].split()), "answer_characters": len(record["answer"]),
               "citation_count": len(record["cited_source_ids"]), "source_count": len(record["sources"]),
               "retrieval_seconds": record["retrieval_seconds"], "generation_seconds": record["generation_seconds"],
               "wait_seconds": wait,
               "observed_components_seconds": record["retrieval_seconds"] + record["generation_seconds"] + wait if wait is not None else None,
               **{k: usage.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens", "thought_tokens")},
               "response_file": item["path"].relative_to(ROOT).as_posix(),
               "response_sha256": record["record_sha256"], "rationale": review["rationale"]}
        rows.append(row)
        dossier.append({"question_id": question["id"], "question": question["question"],
                        "reference_answer": question["reference_answer"], "answer": record["answer"],
                        "sources": record["sources"], "assessment": review})
    output = Path(output)
    save_csv(output / "answer_evaluation.csv", rows)
    global_row = {"category": "all", **aggregate(rows)}
    categories = [{"category": category, **aggregate([r for r in rows if r["category"] == category])}
                  for category in dict.fromkeys(r["category"] for r in rows)]
    save_csv(output / "evaluation_summary.csv", [global_row, *categories])
    save_csv(output / "complementary_results.csv", complementary_inventory())
    (output / "evidence_dossier.json").write_text(json.dumps(dossier, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    provenance = {"batch": BATCH, "evaluation_type": "assisted", "human_validation": "pending",
                  "journal_sha256": file_hash(journal_path), "review_sha256": file_hash(reviews_path),
                  "questions_sha256": reviews["questions_sha256"],
                  "code_sha256": file_hash(Path(__file__)),
                  "response_file_sha256": {r["response_file"]: file_hash(ROOT / r["response_file"]) for r in rows},
                  "assignment_sha256": file_hash(ROOT / "Projet_RAG.pdf"),
                  "sample_size": 20, "api_called_now": False, "retrieval_executed": False}
    (output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows, [global_row, *categories]


def figures(rows, summaries, output=OUTPUT):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output = Path(output) / "figures"
    output.mkdir(exist_ok=True)
    names = []
    def finish(fig, name):
        fig.tight_layout()
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        names.append(name)
    fig, ax = plt.subplots(figsize=(9,4))
    labels = ("exactitude", "complétude", "fidélité", "pertinence", "citations", "absence d'ajouts", "concision")
    ax.bar(labels, [summaries[0][c+"_mean"] for c in CRITERIA], color="#256a9b")
    ax.set(ylim=(0,2.2), ylabel="Note assistée / 2", title="Gemini v3 : moyennes (n affiché par critère)")
    ax.tick_params(axis="x", rotation=25)
    for i, c in enumerate(CRITERIA):
        ax.text(i, summaries[0][c+"_mean"]+0.04, f"n={summaries[0][c+'_n']}", ha="center")
    finish(fig,"assisted_scores.png")
    fig, ax = plt.subplots(figsize=(9,4))
    cats = summaries[1:]
    ax.bar(range(len(cats)), [r["answer_rate"]*100 for r in cats], color="#389680")
    ax.set_xticks(range(len(cats)), [r["category"] for r in cats], rotation=15)
    ax.set(ylim=(0,110), ylabel="Réponses générées (%)", title="Taux de réponse par catégorie (5 questions chacune)")
    finish(fig,"answer_rate_by_category.png")
    fig, ax = plt.subplots(figsize=(11,4))
    ids = [r["question_id"] for r in rows]
    bottom = [0.0]*len(rows)
    for key, label in (("retrieval_seconds","Retrieval sauvegardé"),("generation_seconds","API active"),("wait_seconds","Attente limiteur")):
        vals = [r[key] or 0 for r in rows]
        ax.bar(ids, vals, bottom=bottom, label=label)
        bottom = [a+b for a,b in zip(bottom, vals)]
    ax.set(ylabel="Secondes", title="Composantes temporelles sauvegardées (pas un temps mur complet)")
    ax.tick_params(axis="x", rotation=60)
    ax.legend()
    finish(fig,"generation_timings.png")
    fig, ax = plt.subplots(figsize=(11,4))
    vals = [r["prompt_tokens"] or 0 for r in rows]
    ax.bar(ids, vals, label="Entrée")
    ax.bar(ids, [r["completion_tokens"] or 0 for r in rows], bottom=vals, label="Sortie")
    ax.tick_params(axis="x", rotation=60)
    ax.set(ylabel="Tokens déclarés", title="Tokens par question ; totaux API conservés séparément")
    ax.legend()
    finish(fig,"generation_tokens.png")
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    rows, summaries = evaluate()
    print(json.dumps(summaries, ensure_ascii=False, indent=2))
    print("Figures:", figures(rows, summaries))


if __name__ == "__main__":
    main()
