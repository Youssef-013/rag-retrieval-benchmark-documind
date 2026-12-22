"""Read-only views and LaTeX must reproduce the archived responses and scores."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]


def module_at(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evidence = module_at("category_evidence", ROOT / "report/screenshots/show_evidence.py")
latex = module_at("category_latex", ROOT / "report/build_ex08_appendix.py")


class EvidenceReportTests(unittest.TestCase):
    def test_four_categories_cover_twenty_answers_in_full(self):
        answers = evidence.saved_answers()
        seen = []
        for view, category in enumerate(evidence.CATEGORIES, 3):
            out = io.StringIO()
            with redirect_stdout(out):
                evidence.show(8, view)
            text = out.getvalue()
            self.assertEqual(text.count("Réponse : "), 5)
            self.assertEqual(text.count("Statut : "), 5)
            self.assertEqual(text.count("Notes : "), 5)
            self.assertNotIn("[…]", text)
            selected = [a for a in answers if a["category"] == category]
            seen.extend(a["question_id"] for a in selected)
            blocks = re.findall(r"Réponse : (.*?)\nStatut :", text, flags=re.S)
            self.assertEqual([" ".join(b.split()) for b in blocks], [" ".join(a["answer"].split()) for a in selected])
            self.assertIn("validation humaine : pending", text)
            self.assertLessEqual(max(map(len, text.splitlines())), 104)
        self.assertEqual(seen, [f"Q{i:02d}" for i in range(1,21)])

    def test_two_existing_views_remain_available(self):
        for view, expected in ((1,"Tokens totaux : 39813"),(2,"Preuve S3")):
            out = io.StringIO()
            with redirect_stdout(out):
                evidence.show(8,view)
            self.assertIn(f"PREUVE {view}/2",out.getvalue())
            self.assertIn(expected,out.getvalue())

    def test_cli_rejects_extra_views_for_other_exercises(self):
        result = subprocess.run([sys.executable,"-B",str(ROOT/"report/screenshots/show_evidence.py"),
                                 "--exercise","1","--view","3"],capture_output=True)
        self.assertEqual(result.returncode,2)

    def test_latex_contains_all_twenty_unabridged_answers_and_scores(self):
        appendix = (ROOT/"report/appendices/ex08_answers.tex").read_text(encoding="utf-8")
        summary = (ROOT/"report/sections/ex08_individual_summary.tex").read_text(encoding="utf-8")
        self.assertEqual(appendix.count(r"\subsection{"),20)
        for answer in evidence.saved_answers():
            self.assertIn(latex.tex(answer["answer"]),appendix)
            self.assertIn(latex.tex(answer["question"]),summary)
            self.assertIn(latex.scores(answer),appendix)
            self.assertIn(latex.scores(answer),summary)
            self.assertIn(answer["assessment"]["response_sha256"],appendix)
        self.assertIn("validation humaine en attente",summary)

    def test_latex_escapes_reserved_characters(self):
        self.assertEqual(latex.tex("A&B_50%"),r"A\&B\_50\%")


if __name__ == "__main__":
    unittest.main()
