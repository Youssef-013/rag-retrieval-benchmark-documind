"""Display saved experimental evidence for manual screenshots; never run experiments."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import textwrap


ROOT = Path(__file__).resolve().parents[2]
CATEGORIES = ("définition", "fonctionnement", "information précise", "combinaison d'informations")
CRITERIA = ("exactitude", "completude", "fidelite", "pertinence", "citations", "hallucinations", "concision")


def saved_answers():
    """Bind every displayed answer and score to its archived v3 response."""
    dossier = read("results/exercise8/evidence_dossier.json")
    with (ROOT / "results/exercise8/answer_evaluation.csv").open(encoding="utf-8", newline="") as handle:
        evaluations = list(csv.DictReader(handle))
    if len(dossier) != 20 or [r["question_id"] for r in evaluations] != [f"Q{i:02d}" for i in range(1,21)]:
        raise ValueError("Expected the twenty archived reference questions")
    by_id = {d["question_id"]: d for d in dossier}
    if len(by_id) != 20:
        raise ValueError("Duplicate or missing evidence dossiers")
    answers = []
    for row in evaluations:
        item = by_id[row["question_id"]]
        record = read(row["response_file"])
        body = {k:v for k,v in record.items() if k != "record_sha256"}
        checksum = sha256(json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest()
        settings = record["identity"]["settings"]
        if (checksum != record["record_sha256"] or checksum != row["response_sha256"]
                or checksum != item["assessment"]["response_sha256"]
                or record["question"] != item["question"] or record["answer"] != item["answer"]
                or record["sources"] != item["sources"] or record["status"] != row["status"]
                or (settings["prompt_version"],settings["chunking_configuration"],settings["top_k"]) != (3,"S3",3)
                or row["evaluation_type"] != "assisted" or row["human_validation"] != "pending"):
            raise ValueError("Archived answer, context or assessment provenance differs")
        for key in CRITERIA:
            value = item["assessment"]["scores"][key]
            if row[key] != ("" if value is None else str(value)):
                raise ValueError("Saved evaluation scores differ")
        answers.append({**item, "category": row["category"], "status": record["status"],
                        "cited_source_ids": record["cited_source_ids"], "response_file": row["response_file"]})
    if Counter(a["category"] for a in answers) != Counter({c:5 for c in CATEGORIES}):
        raise ValueError("Five questions per category required")
    return answers


def show_category(view):
    category = CATEGORIES[view - 3]
    print("Catégorie :", category, "| Gemini v3 / E5 / S3 / Top-3")
    print("Notes ASSISTÉES /2 ; validation humaine : pending. N/A = non applicable.")
    print(textwrap.fill("Ordre des notes : Exactitude / Complétude / Fidélité / Pertinence / Citations / Absence d'ajouts / Concision", width=104))
    for item in (a for a in saved_answers() if a["category"] == category):
        print("\n" + textwrap.fill(item["question_id"] + " — " + item["question"], width=104))
        print(textwrap.fill(item["answer"], width=104, initial_indent="Réponse : ", subsequent_indent="          "))
        print("Statut :", item["status"], "| Citations :", ", ".join(f"[{s}]" for s in item["cited_source_ids"]) or "aucune (abstention)")
        print("Notes :", " / ".join("N/A" if item["assessment"]["scores"][c] is None else str(item["assessment"]["scores"][c]) for c in CRITERIA))


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def rows(name):
    with (ROOT / "results/metrics" / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def excerpt(text, maximum=270):
    flat = " ".join(text.split())
    print(textwrap.fill(flat[:maximum] + (" […]" if len(flat) > maximum else ""), width=104))


def quality_table(records):
    print(f"{'ID':<5} {'Modèle':<9} {'Chunks':<7} {'P@5':>8} {'R@5':>8} {'MRR':>8} {'FAISS ms':>11}")
    for r in records:
        print(f"{r['experiment_id']:<5} {r['model']:<9} {r['configuration']:<7} "
              f"{float(r['precision_at_5']):8.4f} {float(r['recall_at_5']):8.4f} "
              f"{float(r['mrr']):8.4f} {float(r['mean_search_seconds'])*1000:11.4f}")


def show(exercise, view):
    print(f"DOCUMIND — EXERCICE {exercise} — " + (f"VUE {view}/6" if exercise == 8 and view > 2 else f"PREUVE {view}/2"))
    print("Lecture locale des résultats sauvegardés ; aucune expérience n'est relancée.")
    print("=" * 104)
    if exercise == 1:
        corpus = read("data/processed/corpus.json")
        if view == 1:
            print("Source : data/processed/corpus.json | Documents :", corpus["document_count"])
            for phase, stats in corpus["statistics"].items():
                print(phase, ":", stats)
            print("Prétraitement : NFC ; accents et paragraphes préservés ; sans stemming/lemmatisation.")
            for d in corpus["documents"]:
                print(f"{d['metadata']['id']:>9}  {len(d['text']):>7} caractères  {d['metadata']['title']}")
        else:
            print("Trois extraits exacts du corpus nettoyé (affichage abrégé uniquement).")
            for i in (0, 4, 11):
                d = corpus["documents"][i]
                print("\n", d["metadata"]["title"], "| ID", d["metadata"]["id"])
                excerpt(d["text"])
    elif exercise == 2:
        if view == 1:
            print("Source : results/metrics/chunking_statistics.csv | 13 configurations")
            print("Config  Chunks   Caractères : moyenne/min/max     Mots : moyenne/min/max")
            for r in rows("chunking_statistics.csv"):
                print(f"{r['configuration']:<7} {int(r['chunk_count']):6d}   "
                      f"{float(r['mean_characters']):8.2f}/{r['min_characters']:>4}/{r['max_characters']:<5}"
                      f"     {float(r['mean_words']):7.2f}/{r['min_words']:>3}/{r['max_words']}")
        else:
            for config in ("C3", "S3", "P1"):
                chunk = read(f"data/processed/chunks/{config}.json")["chunks"][0]
                print(f"\n{chunk['id']} | [{chunk['start_char']},{chunk['end_char']}) | {chunk['source_metadata']['title']}")
                excerpt(chunk["text"])
    elif exercise == 3:
        if view == 1:
            data = rows("embedding_statistics.csv")
            print("Source : results/metrics/embedding_statistics.csv | 39 expériences")
            print("Modèle    Configs  Dimension  Vecteurs  Encodage(s)  Stockage vecteurs(MiB)  Tronqués/total")
            for model in ("minilm", "e5", "bge_m3"):
                group = [r for r in data if r["model"] == model]
                count = sum(int(r["chunk_count"]) for r in group)
                print(f"{model:<9} {len(group):7} {group[0]['dimension']:>10} {count:9} "
                      f"{sum(float(r['encoding_seconds']) for r in group):12.2f} "
                      f"{sum(int(r['vectors_bytes']) for r in group)/2**20:22.2f} "
                      f"{sum(int(r['truncated_chunks']) for r in group)}/{count}")
            print("Préfixes E5 : passage: / query: ; CPU, float32, vecteurs normalisés.")
        else:
            data = rows("semantic_similarity.csv")
            print("Source : results/metrics/semantic_similarity.csv")
            for model in ("minilm", "e5", "bge_m3"):
                print(model, " | ", " ; ".join(f"{r['pair']}={float(r['cosine_similarity']):.6f}" for r in data if r["model"]==model))
            print("\nA :", data[0]["sentence_a"])
            print("B :", data[0]["sentence_b"])
            print("C :", next(r["sentence_b"] for r in data if r["pair"]=="A-C"))
    elif exercise == 4:
        if view == 1:
            data = rows("indexing_statistics.csv")
            print("Source : results/metrics/indexing_statistics.csv | IndexFlatIP, cosinus normalisé")
            for model in ("minilm", "e5", "bge_m3"):
                group = [r for r in data if r["model"] == model]
                print(f"{model}: {len(group)} index ; dimension {group[0]['dimension']} ; "
                      f"{sum(int(r['ntotal']) for r in group)} vecteurs ; "
                      f"{sum(int(r['index_bytes']) for r in group)/2**20:.2f} MiB ; "
                      f"indexation {sum(float(r['indexing_seconds']) for r in group):.6f} s")
            print("Total :", len(data), "index ;", sum(int(r["ntotal"]) for r in data), "vecteurs indexés.")
            print("Les index ne sont ni chargés ni reconstruits par cette commande.")
        else:
            demo = read("results/retrieval_demo.json")
            first = demo["demonstrations"][0]
            print("Source : results/retrieval_demo.json | Démonstration historique", demo["signature"]["model"], demo["signature"]["configuration"], "K=", demo["signature"]["k"])
            print(first["question"])
            for hit in first["results"]:
                print(f"\n#{hit['rank']} {hit['id']} | score {hit['score']:.6f} | {hit['source']['title']}")
                excerpt(hit["text"], 145)
    elif exercise == 5:
        questions = read("data/annotations/questions.json")
        if view == 1:
            protocol = read("configs/experiments.json")
            print("Sources : configs/experiments.json ; data/annotations/questions.json")
            print("Matrice :", dict(Counter(e["group"] for e in protocol["experiments"])))
            print("Questions :", len(questions["questions"]), "| Références :", sum(len(q["references"]) for q in questions["questions"]))
            for category, count in Counter(q["category"] for q in questions["questions"]).items():
                print(category, ":", count)
            print("Validation du Ground Truth :", questions["manual_review"]["status"])
            print("K principal :", protocol["controlled_variables"]["top_k"], "| Corpus et questions identiques.")
            print("Références indépendantes des chunks ; seuil futur : couverture source >= 50 %.")
        else:
            q = next(q for q in questions["questions"] if q["id"] == "Q17")
            print(textwrap.fill(q["id"] + " " + q["question"], width=104))
            for ref in q["references"]:
                print(f"\n{ref['reference_id']} | document {ref['document_id']} | [{ref['start_char']},{ref['end_char']})")
                print(ref["source"]["title"])
                excerpt(ref["text"], 350)
    elif exercise == 6:
        if view == 1:
            print("Source : results/metrics/evaluation_summary.csv | 12 expériences principales, K=5")
            quality_table([r for r in rows("evaluation_summary.csv") if r["group"] == "primary"])
            print("Archive complète :", len(rows("evaluation_results.csv")), "recherches ; 39 configurations x 20 questions.")
        else:
            data = rows("retrieval_timings.csv")
            print("Source : results/metrics/retrieval_timings.csv | Encodage et FAISS séparés")
            for model in ("minilm", "e5", "bge_m3"):
                encoding = next(r for r in data if r["model"]==model and r["kind"]=="query_encoding")
                searches = [r for r in data if r["model"]==model and r["kind"]=="faiss_search"]
                print(f"{model}: encodage de {encoding['queries']} questions {float(encoding['encoding_seconds']):.6f} s ; "
                      f"chargement modèle {float(encoding['model_load_seconds']):.6f} s")
                print(f"  {len(searches)} index ; recherche FAISS totale sauvegardée "
                      f"{sum(float(r['search_total_seconds']) for r in searches):.6f} s")
            print("Precision = chunks pertinents/K ; Recall = références distinctes couvertes ; MRR = premier pertinent.")
    elif exercise == 7:
        data = rows("evaluation_summary.csv")
        if view == 1:
            print("Comparaison du chunking à E5 fixé (C3/W3/S3/P1)")
            quality_table([r for r in data if r["model"]=="e5" and r["configuration"] in ("C3","W3","S3","P1")])
        else:
            print("Comparaison des embeddings à S3 fixé")
            quality_table([r for r in data if r["configuration"]=="S3"])
        print("Source : results/metrics/evaluation_summary.csv")
        print("Graphiques originaux conservés dans results/figures/ ; notebook 07_analysis.ipynb.")
        print("Temps affichés = recherche FAISS seule ; ne pas les confondre avec l'encodage.")
    elif exercise == 8:
        if view >= 3:
            show_category(view)
            return
        output = ROOT / "results/exercise8"
        if view == 1:
            with (output / "evaluation_summary.csv").open(encoding="utf-8",newline="") as handle:
                data = list(csv.DictReader(handle))
            overall = data[0]
            print("Source : results/exercise8/evaluation_summary.csv | Gemini v3/E5/S3/Top-3")
            print("ÉVALUATION ASSISTÉE — VALIDATION HUMAINE EN ATTENTE (pending)")
            print("Questions :", overall["questions"], "| Réponses :", overall["generated"], "| Abstentions :", overall["abstentions"])
            for name in ("exactitude","completude","fidelite","pertinence","citations","hallucinations","concision"):
                print(f"{name:<15} moyenne /2 = {float(overall[name+'_mean']):.2f} | n={overall[name+'_n']}")
            print("Hallucinations : 2 = aucun ajout non soutenu repéré ; N/A pour les abstentions.")
            print("Tokens totaux :", overall["total_tokens_sum"], "| API active moyenne :", f"{float(overall['generation_seconds_mean']):.3f} s")
            print("Les trois abstentions Q17/Q18/Q19 sont incluses dans le bilan.")
        else:
            dossier = json.loads((output / "evidence_dossier.json").read_text(encoding="utf-8"))
            q = next(q for q in dossier if q["question_id"] == "Q18")
            print("Q18 — Cas d'abstention malgré la présence des informations")
            print("Réponse Gemini sauvegardée :", q["answer"])
            for evidence in q["assessment"]["evidence"]:
                print("\nPreuve", evidence["source_id"])
                excerpt(evidence["quote"], 350)
            print("\nInterprétation assistée : contexte suffisant ; échec de synthèse, cause interne non enregistrée.")
            print("Aucune nouvelle génération ; validation humaine toujours pending.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exercise", type=int, choices=range(1,9), required=True)
    parser.add_argument("--view", type=int, choices=range(1,7), required=True)
    args = parser.parse_args()
    if args.exercise != 8 and args.view > 2:
        parser.error("Les vues 3 à 6 sont réservées à l'exercice 8.")
    show(args.exercise, args.view)


if __name__ == "__main__":
    main()
