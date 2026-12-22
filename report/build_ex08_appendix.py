"""Build LaTeX evidence from archived answers; no generation or experimental run."""

from hashlib import sha256
import importlib.util
import json
from pathlib import Path


REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
spec = importlib.util.spec_from_file_location("saved_evidence", REPORT / "screenshots/show_evidence.py")
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def tex(text):
    substitutions = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "$": r"\$",
                     "&": r"\&", "%": r"\%", "#": r"\#", "_": r"\_",
                     "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(substitutions.get(c,c) for c in str(text))


def scores(item):
    return " / ".join("N/A" if item["assessment"]["scores"][c] is None else str(item["assessment"]["scores"][c])
                      for c in evidence.CRITERIA)


def build():
    answers = evidence.saved_answers()
    summary = [r"\section{Évaluation individuelle des vingt questions}",
               r"\label{sec:ex08-individuel}",
               "Population : Gemini v3, E5/S3/Top-3. Les données proviennent exclusivement des réponses sauvegardées.",
               r"\textbf{Notes assistées ; validation humaine en attente (pending).}",
               "Ordre des sept notes sur 2 : exactitude, complétude, fidélité, pertinence, citations, absence d'ajouts non soutenus, concision.",
               "N/A signifie non applicable et non zéro. Une abstention obtient 0 en exactitude opérationnelle et complétude sans être assimilée à une affirmation fausse.",
               r"\small", r"\setlength{\tabcolsep}{4pt}", r"\renewcommand{\arraystretch}{1.15}",
               r"\begin{longtable}{@{}p{0.06\linewidth}p{0.45\linewidth}p{0.14\linewidth}p{0.27\linewidth}@{}}",
               r"\caption{Bilan individuel ; réponses intégrales et justifications en annexe.}\label{tab:ex08-individuel}\\",
               r"\toprule ID & Question & Statut & Notes assistées \\ \midrule", r"\endfirsthead",
               r"\toprule ID & Question & Statut & Notes assistées \\ \midrule", r"\endhead",
               r"\bottomrule\endfoot"]
    for a in answers:
        label = "Réponse" if a["status"] == "generated" else "Abstention"
        summary.append(tex(a["question_id"]) + " & " + tex(a["question"]) + " & " + label + " & " + tex(scores(a)) + " " + chr(92)*2)
    summary += [r"\end{longtable}", r"\normalsize",
                "Le statut technique generated ne garantit pas la complétude. Les trois abstentions sont Q17, Q18 et Q19 ; le détail de chaque cas est conservé en annexe."]
    appendix = [r"\section{Réponses Gemini détaillées et preuves sauvegardées}",
                r"\label{ann:ex08-reponses}",
                "Les réponses ci-dessous sont reproduites intégralement, avec leurs citations originales ; aucune réponse n'a été régénérée.",
                r"\textbf{L'évaluation est assistée et ne constitue pas une validation humaine.}"]
    for index, a in enumerate(answers):
        if index:
            appendix.append(r"\clearpage")
        appendix += [r"\subsection{" + tex(a["question_id"] + " — " + a["category"]) + "}",
                     r"\label{ann:" + a["question_id"] + "}",
                     r"\textbf{Question.} " + tex(a["question"]), "",
                     r"\textbf{Réponse de référence.} " + tex(a["reference_answer"]), "",
                     r"\textbf{Réponse Gemini sauvegardée.}",
                     r"\begin{quote}" + tex(a["answer"]) + r"\end{quote}",
                     r"\textbf{Statut exact :} \texttt{" + tex(a["status"]) + "}. " +
                     r"\textbf{Citations :} " + tex(" ".join("["+s+"]" for s in a["cited_source_ids"]) or "Aucune (abstention)."), "",
                     r"\textbf{Notes assistées (ordre du tableau principal) :} " + tex(scores(a)) + ".", "",
                     r"\textbf{Justification assistée.} " + tex(a["assessment"]["rationale"]), "",
                     r"\textbf{Passages réellement transmis :}", r"\begin{itemize}[nosep,leftmargin=*]"]
        for source in a["sources"]:
            appendix.append(r"\item " + tex("["+source["citation_id"]+"] "+source["source"]["title"])
                            + r" ; \texttt{" + tex(source["chunk_id"]) + "} ; "
                            + tex(f"positions [{source['start_char']}, {source['end_char']})"))
        appendix += [r"\end{itemize}", r"\textbf{Extraits justifiant l'évaluation :}", r"\begin{itemize}[nosep,leftmargin=*]"]
        for e in a["assessment"]["evidence"]:
            appendix.append(r"\item " + tex("["+e["source_id"]+"] « "+e["quote"]+" »"))
        appendix += [r"\end{itemize}", r"\textbf{Provenance :} \path{" + a["response_file"] + "}",
                     r"\par\noindent Empreinte de l'enregistrement :\par\noindent\texttt{" + a["assessment"]["response_sha256"] + "}.", ""]
    for directory in ("sections", "appendices"):
        (REPORT / directory).mkdir(exist_ok=True)
    (REPORT / "sections/ex08_individual_summary.tex").write_text("\n".join(summary)+"\n",encoding="utf-8")
    (REPORT / "appendices/ex08_answers.tex").write_text("\n".join(appendix)+"\n",encoding="utf-8")
    sources = [ROOT / p for p in ("results/exercise8/evidence_dossier.json", "results/exercise8/answer_evaluation.csv")]
    sources += [ROOT / a["response_file"] for a in answers]
    provenance = {"question_count":20,"evaluation_type":"assisted","human_validation":"pending",
                  "source_sha256":{p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in sources}}
    (REPORT / "ex08_sources.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print("20 summary rows and 20 detailed archived answers exported to LaTeX; human validation pending.")


if __name__ == "__main__":
    build()
