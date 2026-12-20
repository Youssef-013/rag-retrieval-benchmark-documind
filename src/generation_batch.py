"""Sequential, resumable reference-question generation; Groq is opt-in only."""

from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tempfile

from src.generation import (
    ROOT, ERRORS, GenerationError, Generator, SafeArgumentParser, canonical,
    compute_identity, guard_secret, load_compatible_record, load_settings, project_path,
)

DIMENSIONS = ("correction", "faithfulness", "hallucinations", "pertinence", "citations")
REVIEW_FIELDS = ("question_id", "category", "question", "reference_answer",
                 "response_file", "response_sha256", *DIMENSIONS,
                 "reviewer", "reviewed_at", "comments")
BATCH_ERRORS = {
    "questions": "Les 20 questions approuvées ne correspondent pas au Ground Truth figé.",
    "resume": "Ce lot existe déjà : utiliser --resume pour le reprendre.",
    "journal": "Journal incompatible ou altéré ; vérifier les fichiers sans relancer les appels.",
    "review": "Grille humaine incompatible : conserver les notes et vérifier manuellement.",
    "limit": "La limite doit être un entier entre 1 et 20.",
    "local": "Échec local du batch ; aucun détail sensible n’est affiché.",
}


class BatchError(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(BATCH_ERRORS[code])


def load_questions(path=None):
    """Pin the approved annotations to the existing exercise-5 protocol, read-only."""
    protocol = json.loads((ROOT / "configs/experiments.json").read_text(encoding="utf-8"))
    specification = protocol["inputs"]["questions"]
    path = Path(path) if path is not None else project_path(specification["path"])
    try:
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != specification["sha256"]:
            raise BatchError("questions")
        annotation = json.loads(raw.decode("utf-8"))
        questions = annotation["questions"]
        categories = ("définition", "fonctionnement", "information précise", "combinaison d'informations")
        if (annotation["manual_review"]["status"] != "approved"
                or [q["id"] for q in questions] != [f"Q{i:02d}" for i in range(1, 21)]
                or len({q["question"] for q in questions}) != 20
                or Counter(q["category"] for q in questions) != Counter({c: 5 for c in categories})
                or len({r["reference_id"] for q in questions for r in q["references"]}) != 40):
            raise BatchError("questions")
        guard_secret(annotation)
        return questions, specification["sha256"]
    except GenerationError:
        raise
    except Exception:
        raise BatchError("questions") from None


def atomic_text(path, text):
    """Replace only mutable batch outputs, never the immutable response cache."""
    path = Path(path)
    guard_secret(str(path))
    guard_secret(text)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                         dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_json(path, value):
    guard_secret(value)
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare_review(path, questions):
    """Create a blank grid, or validate and preserve an existing grid byte for byte."""
    path = Path(path)
    if path.exists():
        text = path.read_text(encoding="utf-8")
        guard_secret(text)
        reader = csv.DictReader(io.StringIO(text))
        rows = list(reader)
        if reader.fieldnames != list(REVIEW_FIELDS) or len(rows) != 20:
            raise BatchError("review")
        for row, question in zip(rows, questions):
            if (any(row[field] != question[key] for field, key in
                    (("question_id", "id"), ("category", "category"), ("question", "question"),
                     ("reference_answer", "reference_answer")))
                    or any(row[field] not in ("", "0", "1", "2") for field in DIMENSIONS)):
                raise BatchError("review")
        return
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
    writer.writeheader()
    for question in questions:
        writer.writerow({"question_id": question["id"], "category": question["category"],
                         "question": question["question"], "reference_answer": question["reference_answer"]})
    atomic_text(path, stream.getvalue())


def prepare_files(directory=None):
    """Prepare human-only files without retrieval, model loading or any API client."""
    questions, questions_sha = load_questions()
    directory = Path(directory) if directory is not None else ROOT / "results/generation"
    prepare_review(directory / "human_review.csv", questions)
    plan = {"schema_version": 1, "status": "prepared_not_executed",
            "questions_sha256": questions_sha, "question_ids": [q["id"] for q in questions],
            "rubric": "configs/generation_review.json", "scores": "not_assigned",
            "notes": "Template only; no retrieval or generation performed by preparation."}
    write_json(directory / "preparation.json", plan)


def batch_identity(settings, questions, questions_sha):
    return {"schema_version": 1, "questions_sha256": questions_sha,
            "generation_identity": compute_identity(settings, questions[0]["question"])}


def batch_directory(settings, identity):
    return project_path(settings["cache_dir"]) / "batches" / sha256(canonical(identity)).hexdigest()


def save_journal(path, journal):
    body = {key: value for key, value in journal.items() if key != "journal_sha256"}
    journal["journal_sha256"] = sha256(canonical(body)).hexdigest()
    write_json(path, journal)


def read_journal(path, identity, mode):
    try:
        journal = json.loads(Path(path).read_text(encoding="utf-8"))
        guard_secret(journal)
        body = {key: value for key, value in journal.items() if key != "journal_sha256"}
        if (journal["identity"] != identity or journal["mode"] != mode
                or journal["journal_sha256"] != sha256(canonical(body)).hexdigest()
                or not isinstance(journal["questions"], dict)):
            raise BatchError("journal")
        return journal
    except GenerationError:
        raise
    except Exception:
        raise BatchError("journal") from None


def run_batch(settings, *, live=False, limit=20, resume=False, generator=None):
    """One Generator retains E5/index; each successful response precedes its journal entry.

    A limit selects the first N reference questions, including cached questions.
    Stop on the first error; do not automatically retry potentially billable calls.
    """
    if type(limit) is not int or not 1 <= limit <= 20:
        raise BatchError("limit")
    questions, questions_sha = load_questions()
    # The single-question cache identity is unchanged by the batch wrapper.
    identity = batch_identity(settings, questions, questions_sha)
    guard_secret(identity)
    directory = batch_directory(settings, identity)
    mode = "live" if live else "dry_run"
    path = directory / (mode + ".json")
    if path.exists() and not resume:
        raise BatchError("resume")
    journal = read_journal(path, identity, mode) if path.exists() else {
        "schema_version": 1, "identity": identity, "mode": mode,
        "created_at": datetime.now(timezone.utc).isoformat(), "questions": {},
    }
    prepare_review(directory / "human_review.csv", questions)
    journal.update(status="running", selected_limit=limit)
    save_journal(path, journal)
    engine = generator if generator is not None else Generator(settings)
    for question in questions[:limit]:
        identifier = question["id"]
        try:
            # Only question text is sent: never reference answers or annotation passages.
            result = engine.run(question["question"], live=live)
            record = result["record"]
            if record["question"] != question["question"]:
                raise BatchError("journal")
            if result["cache_path"]:
                response_path = result["cache_path"]
            else:
                preview = directory / "previews" / (identifier + ".json")
                write_json(preview, record)
                response_path = str(preview)
            journal["questions"][identifier] = {
                "question_id": identifier, "category": question["category"],
                "question": question["question"], "status": record["status"],
                "response_file": response_path, "response_sha256": record["record_sha256"],
                "reused": result["reused"],
                "reused_previous_prompt": result.get("reused_previous_prompt", False),
                "cache_compatibility": result.get("cache_compatibility", "current"),
                "response_prompt_version": record["identity"].get("settings", {}).get("prompt_version"),
                "api_called_now": live and not result["reused"] and record["api_called"],
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            # Record is already durably saved by Generator, even if this update is interrupted.
            save_journal(path, journal)
        except Exception as error:
            code = error.code if isinstance(error, (GenerationError, BatchError)) else "local"
            journal["questions"][identifier] = {
                "question_id": identifier, "category": question["category"],
                "question": question["question"], "status": "error", "error_code": code,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            journal.update(status="blocked", error_code=code)
            save_journal(path, journal)
            return {"status": "blocked", "error_code": code, "journal": str(path)}
    journal.pop("error_code", None)
    journal["status"] = "completed" if live else "prepared"
    save_journal(path, journal)
    return {"status": journal["status"], "selected": limit, "journal": str(path),
            "human_review": str(directory / "human_review.csv")}


def load_saved_results(settings):
    """Notebook reader: validate current live records; never retrieve or call Groq."""
    questions, questions_sha = load_questions()
    identity = batch_identity(settings, questions, questions_sha)
    path = batch_directory(settings, identity) / "live.json"
    if not path.exists():
        return []
    journal = read_journal(path, identity, "live")
    by_id = {q["id"]: q for q in questions}
    if set(journal["questions"]) - set(by_id):
        raise BatchError("journal")
    rows = []
    for identifier, entry in sorted(journal["questions"].items()):
        question = by_id[identifier]
        if entry["question"] != question["question"] or entry["question_id"] != identifier:
            raise BatchError("journal")
        if entry["status"] == "error":
            rows.append({"question_id": identifier, "status": "error", "error_code": entry["error_code"]})
            continue
        record = load_compatible_record(entry["response_file"], compute_identity(settings, question["question"]))
        if record["record_sha256"] != entry["response_sha256"] or record["question"] != question["question"]:
            raise BatchError("journal")
        rows.append({"question_id": identifier, "category": question["category"],
                     "response_file": entry["response_file"], "record": record})
    return rows


def main(argv=None):
    parser = SafeArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/generation.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Préparer les contextes locaux sans Groq.")
    mode.add_argument("--live", action="store_true", help="Autoriser explicitement les appels Groq.")
    parser.add_argument("--limit", type=int, default=20, help="Premières N questions, caches inclus (1–20).")
    parser.add_argument("--resume", action="store_true", help="Reprendre le lot, réutiliser les réponses vérifiées.")
    args = parser.parse_args(argv)
    try:
        result = run_batch(load_settings(args.config), live=args.live, limit=args.limit, resume=args.resume)
        guard_secret(result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result["status"] == "blocked" else 0
    except BatchError as error:
        print(BATCH_ERRORS[error.code], file=sys.stderr)
    except GenerationError as error:
        print(ERRORS[error.code], file=sys.stderr)
    except Exception:
        print(BATCH_ERRORS["local"], file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
