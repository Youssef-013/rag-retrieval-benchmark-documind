"""Build report tables from saved artifacts only; never run the RAG pipeline."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, pstdev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "generated"
OUT.mkdir(exist_ok=True)
SOURCES = {}


def read(path):
    file = ROOT / path
    SOURCES[path] = hashlib.sha256(file.read_bytes()).hexdigest()
    return json.loads(file.read_text(encoding="utf-8"))


def rows(name, base="results/metrics"):
    file = ROOT / base / name
    SOURCES[str(file.relative_to(ROOT)).replace("\\", "/")] = hashlib.sha256(file.read_bytes()).hexdigest()
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tex(value):
    replacements = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    # Add legal line-break points to extraction artifacts such as dense formulae.
    parts = re.split(r"(\s+)", str(value))
    def escaped(part):
        chunks = [part[i:i+16] for i in range(0, len(part), 16)] if len(part) > 28 else [part]
        return r"\allowbreak{}".join("".join(replacements.get(c, c) for c in chunk) for chunk in chunks)
    return "".join(escaped(part) for part in parts).replace("\u202f", "~").replace("\u00a0", "~")


def num(value, digits=4):
    return f"{float(value):.{digits}f}".replace(".", ",")


def write(name, content):
    (OUT / (name + ".tex")).write_text(content + "\n", encoding="utf-8")


def table(name, caption, columns, data, spec=None):
    spec = spec or ("l" * len(columns))
    if len(data) <= 13:
        content = [r"\begin{table}[!htbp]\centering\small\setlength{\tabcolsep}{4pt}", r"\caption{"+caption+r"}\label{tab:"+name+"}", r"\begin{tabular}{@{}"+spec+"@{}}", r"\toprule", " & ".join(columns)+r"\\\midrule"]
        content += [" & ".join(str(v) for v in row)+r"\\" for row in data]
        content += [r"\bottomrule\end{tabular}\end{table}"]
        write(name, "\n".join(content))
        return
    content = [r"\begingroup\small\setlength{\tabcolsep}{4pt}", r"\begin{longtable}{@{}" + spec + "@{}}", r"\caption{" + caption + r"}\label{tab:" + name + r"}\\", r"\toprule", " & ".join(columns) + r"\\\midrule\endfirsthead", r"\toprule", " & ".join(columns) + r"\\\midrule\endhead"]
    content += [" & ".join(str(v) for v in row) + r"\\" for row in data]
    content += [r"\bottomrule\end{longtable}\endgroup"]
    write(name, "\n".join(content))


corpus = read("data/processed/corpus.json")
questions = read("data/annotations/questions.json")
protocol = read("configs/experiments.json")
analysis = read("results/analysis/analysis_summary.json")
dossier = read("results/exercise8/evidence_dossier.json")
review = read("results/exercise8/assisted_review.json")
chunk = rows("chunking_statistics.csv")
embedding = rows("embedding_statistics.csv")
indexes = rows("indexing_statistics.csv")
summary = rows("evaluation_summary.csv")
individual = rows("evaluation_results.csv")
timings = rows("retrieval_timings.csv")
similarities = rows("semantic_similarity.csv")
generation = rows("answer_evaluation.csv", "results/exercise8")
generation_summary = rows("evaluation_summary.csv", "results/exercise8")
adaptive = rows("summary.csv", "results/adaptive_retrieval")
assert len(corpus["documents"]) == 15 and len(chunk) == 13
assert len(embedding) == len(indexes) == len(summary) == 39
assert sum(int(x["chunk_count"]) for x in embedding) == 35283
assert len({(r["model"], r["configuration"], r["question_id"]) for r in individual}) == len(individual) == 780
assert questions["manual_review"]["status"] == "approved"
assert len(questions["questions"]) == len(dossier) == len(generation) == 20
assert sum(len(q["references"]) for q in questions["questions"]) == 40
assert review["human_validation"]["status"] == "pending"
documents = {d["metadata"]["id"]: d for d in corpus["documents"]}
for q in questions["questions"]:
    for ref in q["references"]:
        assert documents[ref["document_id"]]["text"][ref["start_char"]:ref["end_char"]] == ref["text"]
for r in summary:
    matching = [v for v in individual if v["experiment_id"] == r["experiment_id"]]
    assert len(matching) == 20
    for metric, source in [("precision_at_5", "precision_at_5"), ("recall_at_5", "recall_at_5"), ("mrr", "reciprocal_rank")]:
        assert 0 <= float(r[metric]) <= 1
        assert abs(float(r[metric]) - mean(float(v[source]) for v in matching)) < 1e-12
table("corpus", "Les quinze documents après nettoyage (caractères Unicode).", ["ID", "Titre conservé", "Caractères", "Révision"], [[d["metadata"]["id"], tex(d["metadata"]["title"]), len(d["text"]), d["metadata"]["revision"]["id"]] for d in corpus["documents"]], "rp{8.1cm}rr")
table("cleaning", "Statistiques du corpus avant et après nettoyage.", ["Mesure", "Avant", "Après"], [[tex(k), corpus["statistics"]["before"][k], corpus["statistics"]["after"][k]] for k in ["characters", "bytes_utf8", "words", "paragraphs"]], "lrr")
table("chunks", "Statistiques des treize découpages : moyenne, minimum et maximum.", ["Config.", "Chunks", "Car. moy.", "Min.", "Max.", "Mots moy.", "Min.", "Max."], [[r["configuration"], r["chunk_count"], num(r["mean_characters"], 1), r["min_characters"], r["max_characters"], num(r["mean_words"], 1), r["min_words"], r["max_words"]] for r in chunk], "lrrrrrrr")
table("embedding_models", "Embeddings : totaux des treize configurations par modèle.", ["Modèle", "Dim.", "Tokens max.", "Encodage (s)", "MiB", "Tronqués", "Taux"], [[tex(model), group[0]["dimension"], group[0]["max_tokens"], num(sum(float(r["encoding_seconds"]) for r in group), 2), num(sum(int(r["vectors_bytes"]) for r in group)/2**20, 2), sum(int(r["truncated_chunks"]) for r in group), num(100*sum(int(r["truncated_chunks"]) for r in group)/11761, 2)+r"\%"] for model in ["minilm", "e5", "bge_m3"] for group in [[r for r in embedding if r["model"] == model]]], "lrrrrrr")
table("similarities", "Similarités cosinus réellement sauvegardées (rôle passage pour E5).", ["Modèle", "A--B", "A--C", "B--C"], [[tex(model)] + [num(next(r["cosine_similarity"] for r in similarities if r["model"] == model and r["pair"] == pair), 6) for pair in ["A-B", "A-C", "B-C"]] for model in ["minilm", "e5", "bge_m3"]], "lrrr")
table("bge_times", "BGE-M3 : dispersion descriptive entre configurations, sans répétitions.", ["Config.", "Vecteurs", "Tokens moyens", "Durée (s)", "ms/vecteur"], [[r["configuration"], r["chunk_count"], num(r["mean_input_tokens"], 1), num(r["encoding_seconds"], 2), num(1000*float(r["encoding_seconds"])/int(r["chunk_count"]), 2)] for r in embedding if r["model"] == "bge_m3"], "lrrrr")
table("index_models", "Trente-neuf index IndexFlatIP : sommes par modèle (treize index).", ["Modèle", "Dim.", "Vecteurs", "Indexation (ms)", "Index (octets)"], [[tex(model), group[0]["dimension"], sum(int(r["ntotal"]) for r in group), num(1000*sum(float(r["indexing_seconds"]) for r in group), 3), sum(int(r["index_bytes"]) for r in group)] for model in ["minilm", "e5", "bge_m3"] for group in [[r for r in indexes if r["model"] == model]]], "lrrrr")
table("matrix", "Matrice principale conforme au sujet : K=5 et IndexFlatIP.", ["ID", "Technique", "Variante", "Modèle"], [[r["id"], {"C3":"Caractères", "W3":"Mots", "S3":"Phrases", "P1":"Paragraphes"}[r["chunking_configuration"]], r["chunking_configuration"], tex(r["model"])] for r in protocol["experiments"] if r["group"] == "primary"], "llll")
table("primary", "Résultats des douze expériences principales : moyennes sur vingt questions.", ["ID", "Modèle", "Config.", "P@5", "R@5", "MRR", "FAISS (ms)"], [[r["experiment_id"], tex(r["model"]), r["configuration"], num(r["precision_at_5"]), num(r["recall_at_5"]), num(r["mrr"]), num(1000*float(r["mean_search_seconds"]), 4)] for r in summary if r["group"] == "primary"], "lllrrrr")
table("query_times", "Encodage des vingt requêtes séparé des 260 recherches par modèle.", ["Modèle", "Chargement (s)", "Encodage (s)", "FAISS total (ms)"], [[tex(r["model"]), num(r["model_load_seconds"], 4), num(r["encoding_seconds"], 4), num(1000*sum(float(s["total_search_seconds"]) for s in summary if s["model"] == r["model"]), 4)] for r in timings if r["kind"] == "query_encoding"], "lrrr")
table("chunking_e5", "Comparaison des techniques à E5 fixé, K=5.", ["Config.", "P@5", "R@5", "MRR", "Chunks"], [[r["configuration"], num(r["precision_at_5"]), num(r["recall_at_5"]), num(r["mrr"]), r["chunk_count"]] for r in analysis["chunking_e5"]], "lrrrr")
table("models_s3", "Comparaison des modèles à S3 fixé (693 chunks), K=5.", ["Modèle", "P@5", "R@5", "MRR", "FAISS moyen (ms)"], [[tex(r["model"]), num(r["precision_at_5"]), num(r["recall_at_5"]), num(r["mrr"]), num(r["mean_search_ms"])] for r in analysis["embedding_s3"]], "lrrrr")
for name, key, caption in [("overlap", "overlap", "Effet observé du chevauchement : après moins avant, à taille paramétrée fixe."), ("size", "size_zero_overlap", "Effet observé de la taille à overlap nul : après moins avant.")]:
    table(name, caption, ["Modèle", "Avant", "Après", r"$\Delta$ P@5", r"$\Delta$ R@5", r"$\Delta$ MRR"], [[tex(r["model"]), r["before"], r["after"], num(r["delta_precision_at_5"]), num(r["delta_recall_at_5"]), num(r["delta_mrr"])] for r in analysis[key]], "lllrrr")
table("all_results", "Résultats des 39 configurations, P = principale et C = complémentaire.", ["ID", "Groupe", "Modèle", "Config.", "P@5", "R@5", "MRR"], [[r["experiment_id"], "P" if r["group"] == "primary" else "C", tex(r["model"]), r["configuration"], num(r["precision_at_5"]), num(r["recall_at_5"]), num(r["mrr"])] for r in summary], "llllrrr")
catrows=[]
for category in protocol["categories"]:
    group=[r for r in individual if r["model"] == "e5" and r["configuration"] == "S3" and r["category"] == category]
    catrows.append([tex(category), num(mean(float(r["precision_at_5"]) for r in group)), num(mean(float(r["recall_at_5"]) for r in group)), num(mean(float(r["reciprocal_rank"]) for r in group))])
table("retrieval_categories", "E5/S3 à K=5 : moyennes par catégorie de cinq questions.", ["Catégorie", "P@5", "R@5", "MRR"], catrows, "lrrr")
table("generation_categories", "Génération v3 : bilan par catégorie, évaluations assistées.", ["Catégorie", "Réponses", "Exact./2", "Compl./2", "Tokens"], [[tex(r["category"]), r["generated"]+"/"+r["questions"], num(r["exactitude_mean"],2), num(r["completude_mean"],2), r["total_tokens_sum"]] for r in generation_summary if r["category"] != "all"], "lrrrr")
allgen=next(r for r in generation_summary if r["category"] == "all")
table("generation_scores", "Notes assistées : moyennes sur les cas applicables, sans approbation humaine.", ["Critère", "Moyenne / 2", "Dénominateur"], [[tex(label),num(allgen[key+"_mean"],2),allgen[key+"_n"]] for key,label in [("exactitude","Exactitude opérationnelle"),("completude","Complétude"),("fidelite","Fidélité"),("pertinence","Pertinence"),("citations","Citations"),("hallucinations","Absence d'ajouts non soutenus"),("concision","Concision")]], "lrr")
table("adaptive", "Diagnostic sauvegardé : couverture des documents cibles et références annotées.", ["Question", "Stratégie", "Chunks", "Couv. doc.", "Couv. réf.", "Diversité"], [[r["question_id"], tex(r["strategy"]),r["selected_chunks"], num(r["document_coverage"],3),num(r["reference_coverage"],3),num(r["diversity_proxy"],3)] for r in adaptive], "llrrrr")

excerpts=[]
for index in [0,7,14]:
    doc=corpus["documents"][index]
    text=doc["text"][:420]
    excerpts.append(r"\paragraph{"+tex(doc["metadata"]["title"])+" (ID "+str(doc["metadata"]["id"])+r").} \begin{quote}"+tex(text).replace("\n\n",r"\par ").replace("\n"," ")+r" [\ldots]\end{quote}")
write("corpus_excerpts", "\n".join(excerpts))
examples=[]
for config in ["C3","W3","S3","P1"]:
    payload=read("data/processed/chunks/"+config+".json")
    ordered=sorted(payload["chunks"],key=lambda c:(c["character_count"], c["id"])) if "character_count" in payload["chunks"][0] else sorted(payload["chunks"],key=lambda c:(len(c["text"]), c["id"]))
    examples.append(r"\paragraph{"+config+r" : trois exemples descriptifs.}")
    for label, c in zip(["Minimum","Médiane","Maximum"],[ordered[0],ordered[len(ordered)//2],ordered[-1]]):
        preview=c["text"][:120]
        suffix=r" [\ldots]" if len(c["text"])>120 else ""
        examples.append(r"\noindent\textbf{"+label+r"} : \texttt{"+tex(c["id"])+"}, ["+str(c["start_char"])+", "+str(c["end_char"])+"), "+str(len(c["text"]))+" caractères. "+tex(preview).replace("\n"," ")+suffix+r"\par\smallskip")
write("chunk_examples", "\n".join(examples))
demo=read("results/retrieval_demo.json")
demotex=[]
for n, d in enumerate(demo["demonstrations"],1):
    demotex.append(r"\paragraph{Question "+str(n)+".} "+tex(d["question"])+r"\par")
    for r in d["results"][:3]:
        demotex.append(r"\noindent Rang "+str(r["rank"])+r", cosinus "+num(r["score"],6)+r", \texttt{"+tex(r["id"])+"}. "+tex(r["source"]["title"])+" : « "+tex(r["text"][:180]).replace("\n"," ")+r" [\ldots] »\par\smallskip")
write("demo", "\n".join(demotex))

# Full source reference inventory: exact excerpts, source offsets and revision.
reftex=[r"\section{Inventaire des quarante passages de référence}", r"\label{ann:references}", "Chaque extrait provient du corpus nettoyé. Les positions Unicode sont à fin exclusive. Les références sont figées et indépendantes des découpages ; leur approbation ne garantit pas leur exhaustivité."]
for q in questions["questions"]:
    reftex.append(r"\subsection*{"+q["id"]+" -- "+tex(q["category"])+"}")
    for r in q["references"]:
        reftex.append(r"\noindent\textbf{"+r["reference_id"]+"} -- "+tex(r["source"]["title"])+", document "+str(r["document_id"])+", ["+str(r["start_char"])+", "+str(r["end_char"])+"), révision "+str(r["source"]["revision"]["id"])+r".\par "+tex(r["text"])+r"\par\smallskip")
write("references", "\n".join(reftex))

sources=[r"\section{Provenance et attribution du corpus}",r"\label{ann:provenance}", "Les quinze articles sont attribués aux contributeurs de Wikipédia en français. La licence consignée dans le manifeste est Creative Commons Attribution--Partage dans les mêmes conditions 4.0 (CC BY-SA 4.0). Les liens ci-dessous identifient les versions collectées ; les conditions d'attribution demeurent applicables aux extraits reproduits."]
for d in corpus["documents"]:
    m=d["metadata"]
    sources.append(r"\noindent\textbf{"+tex(m["title"])+r"}. Révision "+str(m["revision"]["id"])+r". \url{"+m["revision"]["url"]+r"}.\par\smallskip")
sources.append(r"\noindent Licence : \url{https://creativecommons.org/licenses/by-sa/4.0/deed.fr}. Les historiques d'auteurs et les dates de révision sont conservés dans \path{data/raw/manifest.json} et \path{data/processed/corpus.json}.")
write("attribution", "\n".join(sources))
# Reuse the previous supplement verbatim, adapting page breaks to the full report.
supplement = ROOT / "report/appendices/ex08_answers.tex"
SOURCES["report/appendices/ex08_answers.tex"] = hashlib.sha256(supplement.read_bytes()).hexdigest()
write("ex08_answers_continuous", supplement.read_text(encoding="utf-8").replace("\\clearpage\n", "\\par\\medskip\n"))
summary_file=ROOT / "report/sections/ex08_individual_summary.tex"
SOURCES["report/sections/ex08_individual_summary.tex"]=hashlib.sha256(summary_file.read_bytes()).hexdigest()
write("ex08_individual_summary",summary_file.read_text(encoding="utf-8").replace("\\small\n","\\footnotesize\n").replace("{1.15}","{1.05}"))
captures=[]
selected={1:1,2:1,3:2,4:2,5:1,6:2,7:1,8:2}
for exercise in range(1,9):
    for view in [1,2]:
        path=ROOT / f"report/screenshots/Ex{exercise}_Capture{view}.png"
        assert path.is_file()
        captures.append({"path":str(path.relative_to(ROOT)).replace("\\","/"),"exercise":exercise,"view":view,"selected_in_report":selected[exercise]==view,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"origin":"existing Windows screenshot supplied in workspace","visual_review":"legible; no secret visible; original unchanged","report_crop":"empty bottom/right margins only" if selected[exercise]==view else None})
(OUT / "capture_inventory.json").write_text(json.dumps({"date":"2026-12-21","available":16,"included":8,"captures":captures},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
provenance={"report_date":"2026-12-21", "operation":"read saved artifacts; arithmetic aggregation and LaTeX export only", "sources_sha256":SOURCES, "checks":{"documents":15,"chunk_configurations":13,"model_chunking_pairs":39,"vectors_from_csv":35283,"questions":20,"references_exact":40,"searches_from_csv":780,"macro_aggregations_consistent":True,"ground_truth":"approved","answer_human_validation":"pending"}}
(OUT / "provenance.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps(provenance["checks"],ensure_ascii=False))
