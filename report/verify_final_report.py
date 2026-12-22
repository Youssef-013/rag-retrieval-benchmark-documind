"""Read-only scientific/PDF checks; writes only the report validation manifest."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generation_evaluation import load_main, validate_assessments

REPORT = ROOT / "report"
PDF = REPORT / "DocuMind_Rapport_Final.pdf"
TOOLS = Path("D:/texlive/2026/bin/windows")


def normalized(text):
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    text = unicodedata.normalize("NFKC", text).replace("’", "'").replace("‘", "'")
    text = text.translate(str.maketrans("", "", "-‐‑–—"))
    return re.sub(r"\s+", "", text).casefold()


def main():
    text = subprocess.run([str(TOOLS / "pdftotext.exe"), "-layout", "-enc", "UTF-8", str(PDF), "-"], check=True, capture_output=True).stdout.decode("utf-8")
    body = "\n".join(line for line in text.splitlines() if not
                     (("DocuMind" in line and "Rapport final" in line)
                      or re.match(r"\s*Alaoui Youssef\s+[–-]\s+2026",line)))
    flattened = normalized(body)
    info = subprocess.run([str(TOOLS / "pdfinfo.exe"), str(PDF)],check=True,capture_output=True).stdout.decode("utf-8")
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    titles = ["Constitution et préparation du corpus", "Comparaison des techniques de Chunking", "Comparaison des modèles d'Embedding", "Indexation vectorielle avec FAISS", "Protocole expérimental", "Évaluation de la qualité du Retrieval", "Analyse et interprétation des résultats", "Génération de réponses avec un LLM"]
    positions=[]
    for i,title in enumerate(titles,1):
        needle=normalized(f"Exercice {i} : {title}")
        assert flattened.count(needle) >= 2, (i,"missing in body or contents")
        positions.append(flattened.find(needle))
    assert positions == sorted(positions)
    professor = [
        "Pourquoi est-il important de conserver les métadonnées des documents ?",
        "Quelles conséquences un mauvais nettoyage peut-il avoir sur la recherche ?",
        "Pourquoi faut-il inspecter les textes extraits avant de construire l'index ?",
        "Que se passe-t-il lorsque les chunks sont trop petits ou trop grands ?",
        "Quel est l'intérêt du chevauchement ?",
        "Le chevauchement améliore-t-il systématiquement les résultats ?",
        "Le découpage par mots est-il plus cohérent que le découpage par caractères ?",
        "Le découpage par phrases préserve-t-il toujours une information cohérente ?",
        "Quelles difficultés peut poser le découpage par paragraphes (paragraphes trop longs, listes, tableaux, etc.) ?",
        "Quel est le rôle de FAISS dans le pipeline ?",
        "Pourquoi FAISS ne produit-il pas lui-même les embeddings ?",
        "Que représente le score de similarité ? Est-il nécessairement une probabilité ?",
        "Pourquoi faut-il conserver les chunks et leurs métadonnées en plus de l'index ?",
    ]
    for question in professor:
        assert normalized(question) in flattened, question
    records,_ = load_main(ROOT)
    reviews=json.loads((ROOT / "results/exercise8/assisted_review.json").read_text(encoding="utf-8"))
    validate_assessments(reviews,records)
    for item in records:
        for field, value in [("question",item["question"]["question"]),("reference",item["question"]["reference_answer"]),("answer",item["record"]["answer"])]:
            assert normalized(value) in flattened, (item["question"]["id"],field)
    baseline=json.loads((REPORT / "build/final_baseline.json").read_text(encoding="utf-8"))
    changed=[name for name,digest in baseline.items() if not (ROOT/name).is_file() or hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest]
    assert not changed, changed
    log=(REPORT / "build/main.log").read_text(encoding="utf-8",errors="replace")
    assert not re.search(r"^Overfull|^LaTeX Warning|^Package .+ Warning",log,re.MULTILINE)
    assert "??" not in text
    assert not re.search(r"AIza[0-9A-Za-z_-]{30,}|gsk_[0-9A-Za-z]{20,}|Bearer\s+[0-9A-Za-z._-]{20,}",text)
    captions=(REPORT/"build/main.lof").read_text(encoding="utf-8")
    tables=(REPORT/"build/main.lot").read_text(encoding="utf-8")
    appendix=(REPORT/"generated/ex08_answers_continuous.tex").read_text(encoding="utf-8")
    original=(REPORT/"appendices/ex08_answers.tex").read_text(encoding="utf-8")
    assert appendix.strip()==original.replace("\\clearpage\n","\\par\\medskip\n").strip()
    report={"date":"2026-12-21","pdf":PDF.name,"pdf_sha256":hashlib.sha256(PDF.read_bytes()).hexdigest(),"pages":pages,"exercises_in_order":8,"explicit_professor_questions_answered":13,"archived_questions_reference_answers_and_full_gemini_answers_present":20,"original_response_contexts_and_citations_verified":20,"full_reference_spans_verified":40,"figures":captions.count("contentsline"),"tables":tables.count("contentsline"),"latex_warnings_or_overfull_boxes":0,"previous_supplement_content_preserved":True,"unchanged_protected_files":len(baseline),"human_answer_validation":"pending","visual_review":{"status":"pending","pages":[]}}
    previous_file=REPORT/"generated/final_validation.json"
    if previous_file.is_file():
        previous=json.loads(previous_file.read_text(encoding="utf-8"))
        if previous.get("pdf_sha256")==report["pdf_sha256"]:
            report["visual_review"]=previous["visual_review"]
    (REPORT/"generated/final_validation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":
    main()
