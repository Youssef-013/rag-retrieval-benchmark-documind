# Batch des 20 questions — Gemini uniquement

`src/generation_batch.py` charge les 20 questions approuvées et figées de
l'exercice 5, vérifie leur empreinte et conserve leurs IDs/catégories.
Une seule instance `Generator` réutilise le retrieval local E5/S3, Top-3.
Ni référence annotée ni réponse de référence ne sont injectées dans le prompt.
Le modèle et le fournisseur viennent de `configs/generation.json`.

## Préparer puis exécuter explicitement

Renseigner une seule fois `.env` à partir du placeholder `.env.example` et vérifier
le projet Free Tier dans AI Studio. Ne pas activer la facturation ni afficher la clé.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m src.generation_batch --dry-run --limit 20 --resume
# À lancer par l'utilisateur : une réponse de référence réelle.
.\.venv\Scripts\python.exe -m src.generation_batch --live --limit 1 --resume
# À lancer par l'utilisateur : les vingt, avec réutilisation des succès Gemini.
.\.venv\Scripts\python.exe -m src.generation_batch --live --limit 20 --resume
```

Un mode est obligatoire ; `--dry-run` et `--live` sont exclusifs. `--limit N`
sélectionne les N premières questions Q01–Q20, caches inclus. `--resume` est
accepté pour un lot neuf et obligatoire pour un journal existant. Le dry-run
peut encoder les questions avec E5 local, mais ne contacte pas Gemini, ne crée
pas d'état de quota et ne génère pas de réponse. Les previews ont `answer=null`.

## Sauvegarde et reprise

Le prompt actif est v5 : les informations de plusieurs passages peuvent être
réunies après examen de chaque composante de la question, sans connaissances
externes et avec les mêmes règles de citations. Une information indispensable
absente de l'ensemble du contexte justifie l'abstention.
La version fait partie de l'identité : le batch v5 est distinct des batches v3 et v4.
Les réponses, journaux et évaluations humaines v3 et v4 restent inchangés et disponibles
dans leur répertoire initial ; `--resume` ne les importe pas dans le lot v5.
Un futur `--live` sur v5 peut donc appeler Gemini même pour une question traitée
en v3 ou v4. Aucun appel réel n'a été lancé pour ce changement de prompt.

Chaque succès est enregistré immédiatement avant la question suivante dans
`results/generation/gemini/<identité>.response.json`, de façon atomique.
Les journaux sont `batches/<identité>/live.json` et `dry_run.json` sous ce même
répertoire. Ils associent chaque ID/catégorie à un fichier de réponse, son
empreinte, son statut, `reused` et `api_called_now`.

Un succès est revérifié dans le cache à la reprise, même si le journal est
incomplet après une interruption. Une corruption bloque ; un preview n'est
jamais un succès. Le cache Gemini ne recherche ni ne transforme les résultats
d'un autre fournisseur. Les anciennes archives et journaux restent à leur place,
intacts. La migration crée une nouvelle identité, pas un lot prétendument achevé.
Les nouveaux succès Gemini seront réutilisés sans chargement d'E5 ou appel API.

Les 429 temporaires bénéficient des retries bornés du limiteur partagé.
Quota journalier/gratuit épuisé, erreur finale, citation invalide ou écriture
échouée arrêtent le lot avec un code fixe, sans texte d'exception brute.
Les retries réseau sont désactivés par défaut. Un timeout/interruption peut
avoir consommé du quota à distance avant sauvegarde : pas de garantie de
facturation unique. Un seul processus batch doit fonctionner à la fois.

## Évaluation humaine préparée

`results/generation/gemini/human_review.csv` est une grille vierge de 20 lignes,
avec questions, catégories et réponses de référence. Chaque lot possède aussi
sa propre grille ; les grilles existantes ne sont pas écrasées. `preparation.json`
indique la préparation seule. Ces fichiers locaux sont ignorés par Git.
`configs/generation_review.json` définit les cinq critères humains 0–2 :
correction, faithfulness, hallucinations, pertinence et citations.
**2 est favorable pour tous les critères ; vide signifie non évalué, jamais zéro.**
Aucun juge LLM ou score sémantique automatique n'est utilisé.

Lire la référence, la réponse et ses trois passages ; reporter fichier et hash
exact de réponse, puis les notes, reviewer, date réelle et commentaires.
Ne pas noter une erreur API, un preview ou une ancienne réponse d'un autre modèle.
Correction se juge contre la référence, fidélité contre le contexte effectivement
récupéré. Une abstention justifiée ne reçoit pas automatiquement 2 partout.
Un seul évaluateur, 20 questions d'un seul corpus et Top-3 limitent la généralisation.
Le notebook `08_generation.ipynb` lit uniquement les nouvelles sauvegardes Gemini
et la grille ; il ne lance ni retrieval, ni modèle, ni API.

Les 149 tests du projet ont réussi hors réseau. Aucune réponse réelle Gemini ni
note humaine n'a été produite par la migration. Les expériences précédentes
restent inchangées. Voir [les quotas](RATE_LIMITING.md).
