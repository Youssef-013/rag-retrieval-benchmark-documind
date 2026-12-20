# Exercice 8 — Batch et évaluation humaine préparée

Le batch réutilise E5 + S3, FAISS Top-3 et `openai/gpt-oss-120b` via
`Generator`, sans modifier le pipeline ni ses signatures de cache. Il utilise
les 20 questions approuvées, vérifiées contre l'empreinte du protocole figé.
Seule la question exacte est transmise : ni réponse de référence ni annotation
ne sont ajoutées au prompt. Une seule instance conserve l'index et E5.

## Commandes PowerShell

Depuis la racine du dépôt :

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m src.generation_batch --dry-run --limit 20 --resume
```

Le dry-run prépare et sauvegarde les contextes locaux sans jamais appeler Groq.
Il peut charger E5 hors ligne et encoder les questions, sans réencoder les chunks.
Les previews ont réponse et usage à `null`. Une réponse réelle déjà compatible
peut être relue, sans appel au service. Pour autoriser les appels réels :

```powershell
# Seulement si la variable n'est pas déjà définie : saisie masquée.
$env:GROQ_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Cle Groq' -AsSecureString)).Password
.\.venv\Scripts\python.exe -m src.generation_batch --live --limit 20 --resume
# Après usage, facultatif : Remove-Item Env:GROQ_API_KEY
```

Un mode est obligatoire et les deux sont exclusifs. `--limit N` sélectionne les
**N premières questions Q01–Q20, caches inclus**, pas N nouveaux appels. Commencer
par `--limit 1` pour un essai manuel. `--resume` est accepté pour un nouveau lot
et obligatoire pour un journal existant. `--config` sélectionne la configuration
de génération. Aucune commande live n'est exécutée par les tests ou le notebook.

### Reprise après la correction des citations

Le prompt est désormais en version 2. La modification de `generation.py` crée
une nouvelle identité de batch et de nouveaux journaux, sans supprimer ni
réécrire les anciens. La reprise reste la même commande avec `--resume`.
Q01 et Q02 sont relues dans leurs caches v1 après validation stricte des
empreintes, des autres paramètres/artefacts et des citations. Leurs messages et
identités originales sont conservés ; le nouveau journal indique
`reused_previous_prompt=true` et `response_prompt_version=1`.
Q03 et les questions sans réponse valide utiliseront le prompt v2 uniquement
lorsque l'utilisateur autorisera une exécution live. Le dry-run prépare les
passages et le prompt sans réessayer Groq. Le notebook peut lire les réponses
historiques référencées par le nouveau journal avec la même compatibilité limitée.
Voir [les règles exactes](GENERATION_GUIDE.md#consignes-de-citation--prompt-version-2).

## Sauvegarde et reprise

Chaque réponse valide est enregistrée immédiatement par `Generator` dans
`results/generation/<empreinte>.response.json`, avant la question suivante.
Question, réponse, passages, citations, modèle demandé/renvoyé, paramètres,
date UTC, latences et tokens disponibles sont conservés. Aucun header HTTP,
raisonnement interne ou credential n'est enregistré. Un usage absent reste `null`.

Les journaux sont `results/generation/batches/<identité>/live.json` et
`dry_run.json`. Ils lient chaque ID/catégorie au fichier et à l'empreinte de
réponse, au statut, à `reused` et à `api_called_now`. L'identité dépend des
questions figées et des paramètres/artefacts du cache existant. Les journaux
ont une empreinte de contenu et sont remplacés atomiquement après chaque étape.
Ces empreintes détectent les altérations accidentelles, sans authentifier les fichiers.

Les succès sont revérifiés via le cache, jamais seulement d'après le journal.
Une interruption entre la sauvegarde de réponse et celle du journal ne provoque
pas de nouvel appel pour cette réponse. Un cache corrompu bloque ; un preview
n'est pas une réponse réussie. Changer les paramètres ou artefacts crée une autre
identité. Modifier les annotations par rapport au protocole figé bloque avant
retrieval. Une reprise entièrement en cache ne charge ni E5 ni index.

Au premier échec réseau, quota, timeout, authentification, citation ou écriture,
le batch s'arrête, retourne un code non nul et enregistre un code d'erreur fixe.
Pas d'exception brute ni de question suivante après une erreur finale. Les 429
minute transitoires sont désormais réessayés avec une temporisation bornée ;
quota journalier, citations et erreurs réseau par défaut arrêtent le batch.
Voir [la politique de temporisation](RATE_LIMITING.md) et ses limites.
Après correction, relancer avec `--live --resume` pour réessayer les questions
échouées/restantes. Un timeout peut avoir été traité et facturé à distance avant
sauvegarde : la reprise ne garantit pas une facturation unique. Utiliser un seul
processus à la fois ; aucun verrou multiprocessus n'est fourni.

`retrieval_seconds` comprend ouverture initiale, chargement E5, encodage et FAISS :
ce n'est pas le temps FAISS seul de l'exercice 6. `generation_seconds` mesure
transport et service Groq, hors préparation/sauvegarde. Les durées et tokens
relus sont ceux de l'appel d'origine. Le budget de complétion peut aussi servir
au raisonnement du modèle, sans produire autant de texte final.

## Grille humaine vierge

`results/generation/human_review.csv` contient les 20 questions et réponses de
référence ; `preparation.json` indique uniquement la préparation. Chaque batch
possède également une grille `human_review.csv`. Une grille existante est
vérifiée et conservée sans écrasement, notes et commentaires compris. Ces fichiers
locaux restent ignorés par Git. La définition versionnée est
`configs/generation_review.json`. Aucun résultat fictif ni note ne sont ajoutés.

Lire la question, la référence, la réponse et les trois passages. Reporter le
`response_file` et le `response_sha256` du journal live dans la grille, puis
renseigner les cinq notes, reviewer, date réelle `reviewed_at` et commentaires.
Le notebook montre les liens, empreintes, réponses et sources sauvegardées.
Ne noter ni previews ni erreurs API. **Vide = non évalué**, jamais zéro.
L'échelle est **0–2, avec 2 toujours favorable**, y compris pour hallucinations.

| Critère | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Correction | Erreur majeure face à la référence | Partiellement correcte / omission essentielle | Correcte et éléments essentiels présents |
| Faithfulness | Affirmations essentielles non soutenues ou contredites | Soutien partiel / extrapolation | Toutes les affirmations soutenues par les passages |
| Hallucinations | Invention majeure | Ajout factuel mineur non soutenu | Aucun ajout non soutenu repéré |
| Pertinence | Hors sujet ou refus injustifié | Incomplète ou indirecte | Directe, concise et adaptée |
| Citations | Absentes, inventées ou soutien essentiel incorrect | Valides mais soutien incomplet/imprécis | Citations soutenant les affirmations associées |

La correction vise la référence ; la fidélité vise le contexte effectivement
récupéré. Une réponse peut être vraie sans être soutenue. Les critères se
recoupent. Les labels sont vérifiés syntaxiquement, pas sémantiquement. Une
abstention justifiée peut être fidèle, sans hallucination et pertinente, mais
ne reçoit pas automatiquement 2 partout : juger les informations demandées et
expliquer la note de citation en l'absence d'affirmation factuelle.
Un seul évaluateur, 20 questions du même corpus, Top-3 et la variabilité des
générations limitent la généralisation. Aucun score automatique, juge LLM,
agrégat ou pondération implicite. L'évaluation humaine reste à effectuer.

## Validation

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_generation*.py' -v
```

Les 142 tests du projet ont réussi, dont les tests de génération avec réseau
bloqué, retrieval et client simulés. Les attentes du limiteur sont simulées.
Le notebook est non exécuté et en lecture seule des résultats sauvegardés.
Une réponse d'essai manuel déjà présente est préservée ; sa question différente
ne l'associe pas automatiquement à une question de référence. La livraison batch
ne lance aucun appel réel et n'ajoute aucune réponse mesurée.

Vérification locale de la correction : `--dry-run --limit 3 --resume` a réussi.
Q01 et Q02 ont été réutilisées sous leur prompt v1 ; Q03 est une prévisualisation
du prompt v2, avec réponse et usage à `null`. E5 a été chargé localement pour
cette dernière question. `api_called_now=false` pour les trois questions ; les
29 fichiers contrôlés avant correction (sauvegardes, journaux et annotations)
sont restés identiques. Le batch live n'a pas été exécuté.
