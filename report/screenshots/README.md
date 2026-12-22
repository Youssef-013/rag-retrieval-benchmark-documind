# Preuves expérimentales — captures Windows à réaliser

**État : aucune capture réalisée (0 PNG).** Deux vues sont conservées pour chacun des exercices ; quatre vues détaillées supplémentaires couvrent les vingt questions de l’exercice 8, soit 20 captures prévues au total.
Le connecteur graphique Windows échoue après deux tentatives :

```text
Computer Use native pipe is unavailable: failed to connect native pipe: The system cannot find the file specified. (os error 2)
```

Les fichiers PNG ci-dessous sont des **noms prévus**, pas des fichiers déjà produits.
Aucune image de terminal n’a été dessinée, fabriquée ou remplacée par un graphique.

## Procédure manuelle sûre

1. Depuis la racine du projet, ouvrir un terminal PowerShell propre (pas le panneau contenant une clé).
2. Choisir une commande ci-dessous. Elle affiche uniquement des résultats sauvegardés, sans calcul expérimental.
3. Agrandir le terminal ; police 18–22 px, environ 110 colonnes. Vérifier qu’aucune ligne utile ne déborde.
4. Ouvrir **Outil Capture** Windows, sélectionner uniquement la sortie lisible, puis enregistrer sous le nom PNG prévu dans `report/screenshots/`.
5. Contrôler le PNG à 100 % : titre, chiffres, légendes, IDs et notes doivent être lisibles.
6. Ne pas cadrer `.env`, les clés, les en-têtes HTTP, l’historique de commandes, les notifications ou des fenêtres personnelles. Préférer recadrer puis refaire la capture ; signaler tout masquage opaque de donnée sensible.
7. Pour une capture du notebook à la place du terminal, ouvrir le notebook indiqué et lire ses sorties **existantes**, sans exécuter ses cellules ni le sauvegarder.
8. Après capture réelle, renseigner le statut, la date réelle, l’auteur et le hash du PNG dans une copie mise à jour du manifeste. Ne pas marquer une capture absente comme réalisée.

Le script utilise uniquement la bibliothèque standard Python et des chemins de données autorisés ; il ne lit pas `.env`, ne charge aucun modèle ni index, ne crée aucun fichier résultat et ne fait aucun accès réseau. Les totaux affichés sont des résumés arithmétiques des CSV archivés, pas de nouvelles mesures. Les extraits des vues historiques sont explicitement abrégés pour l’affichage ; les réponses des nouvelles vues 8/3 à 8/6 sont intégrales, sans troncature. Les originaux restent intacts.

Lancer l’outil de capture manuellement si besoin : `Start-Process snippingtool.exe`.

## Catalogue des 20 captures prévues

| Exercice | PNG prévu | Légende | Notebook de remplacement |
|---|---|---|---|
| 1 | `ex01_corpus_statistiques.png` | Corpus : 15 documents, métadonnées et statistiques avant/après nettoyage. | `notebooks/01_corpus.ipynb` |
| 1 | `ex01_corpus_trois_extraits.png` | Inspection de trois extraits du corpus nettoyé ; accents et paragraphes conservés. | `notebooks/01_corpus.ipynb` |
| 2 | `ex02_chunking_13_configurations.png` | Nombre de chunks et tailles en caractères/mots pour les 13 configurations. | `notebooks/02_chunking.ipynb` |
| 2 | `ex02_chunking_exemples_positions.png` | Exemples réels de chunks C3, S3 et P1 avec IDs, sources et positions. | `notebooks/02_chunking.ipynb` |
| 3 | `ex03_embeddings_dimensions_stockage.png` | Trois modèles : dimensions, temps, stockage et troncature sur les 39 expériences. | `notebooks/03_embeddings.ipynb` |
| 3 | `ex03_similarites_semantiques.png` | Similarités cosinus A-B, A-C et B-C mesurées pour MiniLM, E5 et BGE-M3. | `notebooks/03_embeddings.ipynb` |
| 4 | `ex04_faiss_39_index.png` | IndexFlatIP : 39 index, dimensions et nombres de vecteurs d’après les statistiques sauvegardées. | `notebooks/04_faiss.ipynb` |
| 4 | `ex04_faiss_recherche_top5_sauvegardee.png` | Démonstration historique E5/W2/Top-5 : scores, IDs, sources et extraits, sans nouvelle recherche. | `notebooks/04_faiss.ipynb` |
| 5 | `ex05_protocole_matrice_questions.png` | Matrice 12 principales + 27 complémentaires ; 20 questions, quatre catégories et Ground Truth approuvé. | `notebooks/05_experiments.ipynb` |
| 5 | `ex05_annotations_passages_source.png` | Q17 : références R018/R019 indépendantes des chunks, avec extraits et positions exactes. | `notebooks/05_experiments.ipynb` |
| 6 | `ex06_metriques_12_principales.png` | Precision@5, Recall@5, MRR et temps FAISS des 12 expériences principales ; 780 recherches archivées. | `notebooks/06_evaluation.ipynb` |
| 6 | `ex06_temps_encodage_vs_faiss.png` | Séparation des temps d’encodage des requêtes et des temps de recherche FAISS. | `notebooks/06_evaluation.ipynb` |
| 7 | `ex07_comparaison_chunking_e5.png` | Comparaison C3/W3/S3/P1 à E5 fixé ; mesures de qualité et latence FAISS. | `notebooks/07_analysis.ipynb` |
| 7 | `ex07_comparaison_embeddings_s3.png` | Comparaison MiniLM/E5/BGE-M3 à S3 fixé ; qualité et latence de recherche. | `notebooks/07_analysis.ipynb` |
| 8 | `ex08_gemini_v3_bilan_assiste.png` | Bilan v3/E5/S3/Top-3 : 20 questions, 17 réponses, trois abstentions ; évaluation assistée, validation humaine pending. | `notebooks/08_generation.ipynb` |
| 8 | `ex08_q18_abstention_preuves.png` | Q18 : réponse d’abstention sauvegardée malgré les preuves S2 (vote k-NN) et S3 (marge SVM). | `notebooks/08_generation.ipynb` |
| 8 | `ex08_definition_q01_q05.png` | Q01–Q05 — définition : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending. | `notebooks/08_generation.ipynb` |
| 8 | `ex08_fonctionnement_q06_q10.png` | Q06–Q10 — fonctionnement : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending. | `notebooks/08_generation.ipynb` |
| 8 | `ex08_information_precise_q11_q15.png` | Q11–Q15 — information précise : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending. | `notebooks/08_generation.ipynb` |
| 8 | `ex08_combinaison_q16_q20.png` | Q16–Q20 — combinaison d’informations : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending. | `notebooks/08_generation.ipynb` |

## Commandes de lecture seule pour chaque capture

À exécuter une commande à la fois, puis capturer son affichage réel. `Clear-Host` enlève seulement l’affichage du terminal, pas les fichiers ni l’historique stocké. Ne pas prendre une capture contenant l’historique.

### Exercice 1 — `ex01_corpus_statistiques.png`

Corpus : 15 documents, métadonnées et statistiques avant/après nettoyage.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 1 --view 1
```

### Exercice 1 — `ex01_corpus_trois_extraits.png`

Inspection de trois extraits du corpus nettoyé ; accents et paragraphes conservés.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 1 --view 2
```

### Exercice 2 — `ex02_chunking_13_configurations.png`

Nombre de chunks et tailles en caractères/mots pour les 13 configurations.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 2 --view 1
```

### Exercice 2 — `ex02_chunking_exemples_positions.png`

Exemples réels de chunks C3, S3 et P1 avec IDs, sources et positions.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 2 --view 2
```

### Exercice 3 — `ex03_embeddings_dimensions_stockage.png`

Trois modèles : dimensions, temps, stockage et troncature sur les 39 expériences.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 3 --view 1
```

### Exercice 3 — `ex03_similarites_semantiques.png`

Similarités cosinus A-B, A-C et B-C mesurées pour MiniLM, E5 et BGE-M3.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 3 --view 2
```

### Exercice 4 — `ex04_faiss_39_index.png`

IndexFlatIP : 39 index, dimensions et nombres de vecteurs d’après les statistiques sauvegardées.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 4 --view 1
```

### Exercice 4 — `ex04_faiss_recherche_top5_sauvegardee.png`

Démonstration historique E5/W2/Top-5 : scores, IDs, sources et extraits, sans nouvelle recherche.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 4 --view 2
```

### Exercice 5 — `ex05_protocole_matrice_questions.png`

Matrice 12 principales + 27 complémentaires ; 20 questions, quatre catégories et Ground Truth approuvé.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 5 --view 1
```

### Exercice 5 — `ex05_annotations_passages_source.png`

Q17 : références R018/R019 indépendantes des chunks, avec extraits et positions exactes.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 5 --view 2
```

### Exercice 6 — `ex06_metriques_12_principales.png`

Precision@5, Recall@5, MRR et temps FAISS des 12 expériences principales ; 780 recherches archivées.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 6 --view 1
```

### Exercice 6 — `ex06_temps_encodage_vs_faiss.png`

Séparation des temps d’encodage des requêtes et des temps de recherche FAISS.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 6 --view 2
```

### Exercice 7 — `ex07_comparaison_chunking_e5.png`

Comparaison C3/W3/S3/P1 à E5 fixé ; mesures de qualité et latence FAISS.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 7 --view 1
```

### Exercice 7 — `ex07_comparaison_embeddings_s3.png`

Comparaison MiniLM/E5/BGE-M3 à S3 fixé ; qualité et latence de recherche.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 7 --view 2
```

### Exercice 8 — `ex08_gemini_v3_bilan_assiste.png`

Bilan v3/E5/S3/Top-3 : 20 questions, 17 réponses, trois abstentions ; évaluation assistée, validation humaine pending.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 8 --view 1
```

### Exercice 8 — `ex08_q18_abstention_preuves.png`

Q18 : réponse d’abstention sauvegardée malgré les preuves S2 (vote k-NN) et S3 (marge SVM).

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 8 --view 2
```

## Graphiques originaux conservés

Les graphiques scientifiques restent à leur emplacement initial. Ils ne sont pas des captures d’écran et ne sont pas copiés/renommés en faux screenshots. Pour les capturer dans leur contexte, ouvrir les sorties existantes des notebooks 07 ou 08, sans exécuter de cellule.

- `results/figures/primary_metrics.png`
- `results/figures/quality_vs_latency.png`
- `results/figures/recall_by_chunking.png`
- `results/figures/recall_by_embedding.png`
- `results/figures/truncation_vs_recall.png`
- `results/exercise8/figures/answer_rate_by_category.png`
- `results/exercise8/figures/assisted_scores.png`
- `results/exercise8/figures/generation_timings.png`
- `results/exercise8/figures/generation_tokens.png`

## États de validation à conserver

Contrôles des vues initiales : **16/16 commandes de lecture seule réussies**, au plus
104 caractères par ligne et 25 lignes par vue. Les empreintes des 188 fichiers
de résultats/notebooks/annotations protégés sont inchangées, dont les neuf
graphiques originaux. Ces contrôles textuels ne remplacent pas la vérification
visuelle des PNG : aucun PNG n'a pu être capturé et les drapeaux de lisibilité
et de confidentialité du manifeste restent donc à `false`.

Le Ground Truth approuvé de l’exercice 5 ne doit pas être modifié. L’évaluation des réponses de l’exercice 8 est **assistée** et sa validation humaine reste **pending** : ce statut doit apparaître dans la capture du bilan. Les captures ne constituent pas elles-mêmes une approbation humaine des notes.


## Exercice 8 — quatre vues détaillées de cinq questions

Les vues 1 (bilan) et 2 (diagnostic Q18) sont inchangées. Les vues suivantes lisent les réponses archivées v3 et contrôlent leur correspondance avec le dossier et les notes sauvegardés. Chaque réponse reste intégrale, citations comprises.

### Vue 3 — `ex08_definition_q01_q05.png`

Q01–Q05 — définition : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 8 --view 3
```

### Vue 4 — `ex08_fonctionnement_q06_q10.png`

Q06–Q10 — fonctionnement : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 8 --view 4
```

### Vue 5 — `ex08_information_precise_q11_q15.png`

Q11–Q15 — information précise : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 8 --view 5
```

### Vue 6 — `ex08_combinaison_q16_q20.png`

Q16–Q20 — combinaison d’informations : cinq questions, réponses Gemini v3 intégrales, citations, statuts et notes assistées ; validation humaine pending.

```powershell
$env:PYTHONUTF8 = '1'
Clear-Host
.\.venv\Scripts\python.exe -B report/screenshots/show_evidence.py --exercise 8 --view 6
```

Les notes suivent l’ordre affiché (sept critères sur 2). N/A signifie non applicable ; le critère « absence d’ajouts » est favorable à 2. Le statut reste celui de Gemini. Une catégorie peut occuper plus d’une hauteur de terminal : agrandir la fenêtre ou réaliser plusieurs captures avec suffixes `_part1`, `_part2`, sans couper ni supprimer des réponses et sans réduire la police jusqu’à la rendre illisible. Le manifeste ne déclare toujours aucune capture réellement produite.

Le tableau individuel et l’annexe LaTeX sont documentés dans `report/README.md` ; ils reproduisent les mêmes vingt réponses et notes, sans validation humaine simulée.

Validation complémentaire : **20/20 commandes réussies**, dont les quatre nouvelles vues avec cinq questions chacune et réponses intégrales. Cinq tests ciblés vérifient catégories, intégrité des textes, vues initiales, export LaTeX et échappement des caractères réservés. Les nouvelles vues occupent 50 lignes (vue 3), 48 lignes (vue 4), 41 lignes (vue 5), 43 lignes (vue 6). Leur longueur ne doit pas conduire à tronquer les réponses lors de la capture.
