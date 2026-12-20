"""Separate offline Top-3 / Top-10 / MMR experiment; production is unchanged."""

import argparse
from copy import deepcopy
import csv
import io
import json
import math
from pathlib import Path

import faiss
import numpy as np

from src.embeddings import ROOT, canonical, digest, validate_vectors
from src.evaluation import context, covered_references, query_spec, saved_queries
from src.retrieval import Retriever, load_index, load_source, project_path, validate_k


QUESTION_IDS = ("Q17", "Q18", "Q19")
DEFAULT_OUTPUT = ROOT / "results/adaptive_retrieval"


def select_mmr(candidates, vectors, k=3, lambda_weight=0.5):
    """Greedy MMR on aligned unit vectors; no annotations enter selection.

    lambda * query cosine - (1-lambda) * max cosine to selected passages.
    The first selection is the most query-relevant candidate, even at lambda=0.
    Ties preserve candidate order. Original query scores are never replaced.
    """
    validate_k(k)
    if (type(lambda_weight) not in (int, float) or not math.isfinite(lambda_weight)
            or not 0 <= lambda_weight <= 1):
        raise ValueError("MMR lambda must be in [0,1].")
    vectors = np.asarray(vectors)
    if vectors.ndim != 2 or vectors.shape[1] == 0:
        raise ValueError("Expected a 2D embedding matrix.")
    validate_vectors(vectors, len(candidates), vectors.shape[1])
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("Duplicate candidate IDs.")
    scores = [c["score"] for c in candidates]
    if any(not math.isfinite(s) or not -1.00001 <= s <= 1.00001 for s in scores):
        raise ValueError("Invalid candidate cosine.")
    pairwise = vectors @ vectors.T
    selected, remaining, results = [], list(range(len(candidates))), []
    while remaining and len(selected) < k:
        redundancy = {i: max(float(pairwise[i, j]) for j in selected) if selected else 0.0
                      for i in remaining}
        objective = {i: lambda_weight * scores[i] - (1 - lambda_weight) * redundancy[i]
                     for i in remaining}
        best = max(remaining, key=lambda i: objective[i] if selected else scores[i])
        hit = deepcopy(candidates[best])
        hit.update(source_rank=hit["rank"], rank=len(selected) + 1,
                   mmr_score=objective[best], redundancy_at_selection=redundancy[best])
        results.append(hit)
        selected.append(best)
        remaining.remove(best)
    return results


def describe_selection(hits, references, vectors_by_id):
    """Post-selection evidence coverage, not a semantic sufficiency classifier."""
    matches = [covered_references(h, references) for h in hits]
    covered = set().union(*matches) if matches else set()
    target_docs = {r["document_id"] for r in references}
    docs = {h["document_id"] for h in hits}
    pairs = [float(vectors_by_id[a["id"]] @ vectors_by_id[b["id"]])
             for i, a in enumerate(hits) for b in hits[i+1:]]
    pair_mean = sum(pairs) / len(pairs) if pairs else None
    return {
        "selected_chunks": len(hits), "unique_documents": len(docs),
        "target_documents_present": len(docs & target_docs), "target_documents": len(target_docs),
        "document_coverage": len(docs & target_docs) / len(target_docs),
        "covered_reference_ids": sorted(covered),
        "missing_reference_ids": sorted({r["reference_id"] for r in references} - covered),
        "reference_coverage": len(covered) / len(references),
        "relevant_chunk_fraction": sum(bool(m) for m in matches) / len(hits) if hits else 0.0,
        "mean_query_cosine": sum(h["score"] for h in hits) / len(hits) if hits else 0.0,
        "mean_pairwise_cosine": pair_mean,
        "diversity_proxy": 1 - pair_mean if pair_mean is not None else None,
        "context_characters": sum(len(h["text"]) for h in hits),
    }


def compare(retriever, questions, queries, vectors_by_id, lambda_weight=0.5):
    """One Top-10 search per question; prefixes give classic Top-3 results."""
    records = []
    for question, query in zip(questions, queries):
        candidates = retriever.search_vector(query, k=10)
        if len(candidates) != 10:
            raise ValueError("The experiment requires ten candidates.")
        matrix = np.stack([vectors_by_id[h["id"]] for h in candidates])
        selections = {"top3": deepcopy(candidates[:3]), "top10": deepcopy(candidates),
                      "top10_mmr3": select_mmr(candidates, matrix, 3, lambda_weight)}
        for strategy, hits in selections.items():
            stats = describe_selection(hits, question["references"], vectors_by_id)
            for hit in hits:
                hit["covered_reference_ids"] = sorted(covered_references(hit, question["references"]))
            records.append({"question_id": question["id"], "question": question["question"],
                            "strategy": strategy, "statistics": stats, "passages": hits})
    return records


def run_experiment(lambda_weight=0.5):
    ctx = context()
    settings = ctx["inputs"]["retrieval_config"]
    faiss.omp_set_num_threads(settings["threads"])
    source = load_source(settings, "e5", "S3")
    index_dir = project_path(settings["indexes_dir"]) / "e5/S3"
    index, _ = load_index(index_dir, source)
    metadata, queries = saved_queries(ctx, "e5")
    if metadata["signature"]["runtime"] != source["runtime"]:
        raise ValueError("Saved query and passage models differ.")
    retriever = Retriever(index, source["chunks"], source["runtime"], source["embedding_settings"], "e5")
    all_questions = ctx["inputs"]["questions"]["questions"]
    positions = {q["id"]: i for i, q in enumerate(all_questions)}
    questions = [all_questions[positions[qid]] for qid in QUESTION_IDS]
    selected_queries = queries[[positions[qid] for qid in QUESTION_IDS]]
    vectors_by_id = dict(zip(source["ids"], source["vectors"]))
    records = compare(retriever, questions, selected_queries, vectors_by_id, lambda_weight)
    query_dir, _, _, _ = query_spec(ctx, "e5")
    paths = [ROOT / "src/adaptive_retrieval.py", ROOT / "configs/experiments.json",
             ROOT / "configs/evaluation.json", ROOT / "configs/retrieval.json",
             project_path(settings["corpus"]), project_path(settings["chunks_dir"]) / "S3.json",
             project_path(ctx["protocol"]["inputs"]["questions"]["path"])]
    for directory, names in ((index_dir, ("index.faiss", "chunk_ids.json", "metadata.json")),
                             (query_dir, ("embeddings.npy", "chunk_ids.json", "metadata.json")),
                             (project_path(settings["embeddings_dir"]) / "e5/S3",
                              ("embeddings.npy", "chunk_ids.json", "metadata.json"))):
        paths.extend(directory / name for name in names)
    return {"schema_version": 1, "model": "e5", "chunking": "S3", "candidate_k": 10,
            "selected_k": 3, "lambda_weight": lambda_weight,
            "selection_uses_annotations": False, "query_embeddings_reused": True,
            "model_loaded": False, "api_called": False,
            "minimum_reference_coverage": 0.5,
            "input_sha256": {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in paths},
            "records": records}


def save_results(output, payload):
    rows = []
    passages = ["# Passages récupérés — expérience locale E5/S3", "",
                "Scores = cosinus question/chunk ; ordre MMR = ordre de sélection.", ""]
    for record in payload["records"]:
        stats = record["statistics"]
        row = {"question_id": record["question_id"], "strategy": record["strategy"], **stats}
        for key in ("covered_reference_ids", "missing_reference_ids"):
            row[key] = ";".join(row[key])
        rows.append(row)
        passages += [f"## {record['question_id']} — {record['strategy']}", "", record["question"], ""]
        for hit in record["passages"]:
            passages += [f"### {hit['rank']}. {hit['id']} — {hit['source']['title']}", "",
                         f"Cosinus : {hit['score']:.9f} ; positions : [{hit['start_char']}, {hit['end_char']})",
                         "", "```text", hit["text"], "```", ""]
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    files = {"summary.csv": buffer.getvalue().encode("utf-8"),
             "details.json": (json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
             "passages.md": "\n".join(passages).encode("utf-8"),
             "provenance.json": (json.dumps({k: v for k, v in payload.items() if k != "records"},
                                            ensure_ascii=False, indent=2) + "\n").encode("utf-8")}
    output = Path(output)
    for name, content in files.items():
        path = output / name
        if path.exists() and path.read_bytes() != content:
            raise FileExistsError("Existing experiment differs; choose a new --output-dir.")
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = output / name
        if not path.exists():
            path.write_bytes(content)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--show-passages", action="store_true")
    args = parser.parse_args()
    payload = run_experiment(args.lambda_weight)
    rows = save_results(args.output_dir, payload)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if args.show_passages:
        print((args.output_dir / "passages.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
