# Rapport académique final — DocuMind

Le document à soumettre est **DocuMind_Rapport_Final.pdf**, construit depuis
`main.tex`. Il couvre les huit exercices dans l'ordre et avec les intitulés
du sujet officiel, les treize questions explicites du professeur, les résultats
réels, huit captures Windows et les annexes. Les vingt réponses Gemini v3,
citations et évaluations sont intégrales. Les quarante références source et
les attributions du corpus complètent les annexes.

Les notes de génération sont assistées ; leur validation humaine reste
`pending`. Le Ground Truth des questions est approuvé. Aucun appel API,
chargement de modèle, encodage ou recherche FAISS n'est déclenché par l'export.
Les résultats, les PNG originaux et les notebooks restent inchangés.

## Construction depuis la racine (PowerShell)

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -B report/build_final_report.py
Set-Location report
& 'D:\texlive\2026\bin\windows\pdflatex.exe' -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
& 'D:\texlive\2026\bin\windows\pdflatex.exe' -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
Copy-Item -LiteralPath build/main.pdf -Destination DocuMind_Rapport_Final.pdf
Set-Location ..
.\.venv\Scripts\python.exe -B report/verify_final_report.py
```

Répéter la compilation si LaTeX demande une nouvelle passe. L'export crée
seulement des fichiers sous `report/`. Les tableaux et leurs sources sont
dans `generated/`, avec `provenance.json`, `capture_inventory.json` et
`final_validation.json`. Les rendus de contrôle se trouvent dans `build/` ;
ils ne sont pas des captures Windows ni des résultats expérimentaux.
Le vérificateur contrôle aussi les vingt enregistrements originaux et leurs
contextes, les réponses intégrales dans le PDF, les treize questions du sujet,
la compilation et les empreintes initiales. La relecture visuelle reste une
opération distincte : le statut est conservé uniquement pour un PDF identique.

## Complément antérieur de l'exercice 8 (conservé)

`rapport.tex` reste le complément autonome initial de 22 pages. Ses deux
parties ci-dessous sont reprises dans les annexes du rapport final ; seule
la pagination est adaptée dans une copie générée, sans changer les réponses.

- `sections/ex08_individual_summary.tex` : tableau individuel des 20 questions,
  statuts et sept notes assistées.
- `appendices/ex08_answers.tex` : les 20 réponses intégrales, réponses de
  référence, citations originales, motifs des notes et passages transmis.
- `ex08_sources.json` : empreintes des données et réponses utilisées.

Les données proviennent exclusivement du batch **Gemini v3/E5/S3/Top-3** déjà
sauvegardé. Les jugements sont assistés ; la validation humaine reste `pending`.
Les trois abstentions sont reproduites, sans correction ni régénération.

Depuis la racine du projet :

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -B report/build_ex08_appendix.py
New-Item -ItemType Directory -Force report/build | Out-Null
Push-Location report
try {
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build rapport.tex
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory=build rapport.tex
} finally {
    Pop-Location
}
```

Le PDF est `report/build/rapport.pdf`. Le compilateur et les paquets installés
sont réutilisés ; aucune installation ou connexion n'est nécessaire.
La compilation vérifiée produit 22 pages, avec une question par page en annexe.
Les cinq tests de `tests/test_evidence_report.py` et les vingt commandes de
captures passent. Les réponses, notes, caches et fichiers du pipeline sont inchangés.

Pour intégrer les éléments dans un futur rapport principal, charger `longtable`,
`booktabs`, `enumitem`, `hyperref` et `xurl`, puis inclure depuis `report/` :

```latex
\input{sections/ex08_individual_summary.tex}
% Après les chapitres principaux et l'éventuel \appendix existant :
\appendix
\input{appendices/ex08_answers.tex}
```

Ne pas dupliquer `\appendix` si le rapport a déjà commencé ses annexes.
Les deux fichiers de contenu peuvent être régénérés en lecture des sauvegardes ;
le générateur ne réécrit pas les résultats, les caches ou les notes humaines.
