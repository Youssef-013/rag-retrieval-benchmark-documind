# Comparaison locale Top-3, Top-10 et Top-10 → MMR-3

## Périmètre et reproduction

Expérience exploratoire sur Q17, Q18 et Q19, à partir du Ground Truth approuvé.
Le retrieval de production reste E5/S3, Top-3, prompt v5, sans modification.
Aucun appel Gemini, chargement de modèle, calcul d'embedding, reconstruction
d'index ni installation. Les vecteurs des questions issus de l'exercice 6 sont
réutilisés, avec validation des signatures, IDs ordonnés, normes et dimensions.
L'index et les embeddings des chunks passent par `load_source` et `load_index`.
Les trois questions déclenchent chacune un seul `Retriever.search_vector(k=10)` ;
les trois premiers résultats constituent le Top-3 classique.

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -B -m src.adaptive_retrieval --show-passages
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_adaptive_retrieval.py -v
```

Sorties séparées :

- [Tableau mesuré](../results/adaptive_retrieval/summary.csv).
- [Provenance et empreintes](../results/adaptive_retrieval/provenance.json).
- [Tous les passages, IDs, titres et scores](../results/adaptive_retrieval/passages.md), fichier local non versionné.
- `results/adaptive_retrieval/details.json` : textes exacts, sources, positions,
  références couvertes et détail des choix MMR ; fichier local non versionné.

Une réexécution identique conserve les fichiers identiques. Si les entrées,
le code ou lambda changent, utiliser un nouveau `--output-dir` : aucun résultat
différent existant n'est écrasé. Ne pas sélectionner un lambda sur ces trois
questions puis présenter leur résultat comme une validation indépendante.

## Sélection MMR

Lambda a été fixé à **0,5 avant inspection des résultats**, sans optimisation.
Le premier candidat retenu maximise la similarité à la question. Ensuite :

`MMR(c) = lambda * cos(question, c) - (1-lambda) * max cos(c, sélection)`.

Les cosinus inter-chunks utilisent les embeddings E5 normalisés sauvegardés,
alignés par ID. À égalité, l'ordre initial est conservé. Les scores affichés
restent les cosinus question/chunk ; `mmr_score` est un objectif différent.
L'ordre MMR est l'ordre de sélection, pas un classement décroissant des scores
question/chunk. Seuls les dix candidats sont admissibles. Aucune annotation,
réponse de référence, règle spécifique à Q17–Q19 ou garantie de diversité des
documents n'entre dans la sélection. Il ne s'agit pas d'une adaptation sémantique
aux sous-questions : MMR pénalise seulement la proximité vectorielle.

## Mesures

La couverture documentaire compte les documents des références représentés dans
la sélection, divisés par les deux documents cibles. Elle ne prouve pas que le
bon passage de chaque document est présent.
La couverture des références compte les références distinctes recouvertes à
au moins 50 % de leur longueur, dans le même document, selon l'exercice 6.
La fraction de chunks pertinents utilise cette même règle positionnelle.
Ces mesures ne détectent pas tous les passages sémantiquement équivalents.
La complémentarité vectorielle est approchée par `1 - cosinus inter-chunks moyen` ;
ce proxy n'établit ni la pertinence ni la complémentarité factuelle.

| Question | Stratégie | Documents cibles | Références couvertes | Chunks pertinents | Cosinus question moyen | Diversité vectorielle | Caractères |
|---|---|---:|---:|---:|---:|---:|---:|
| Q17 | Top-3 | 1/2 | 1/2 | 1/3 | 0,863697 | 0,113299 | 1 756 |
| Q17 | Top-10 | 2/2 | 2/2 | 2/10 | 0,854553 | 0,135313 | 6 845 |
| Q17 | MMR-3 | 2/2 | 1/2 | 1/3 | 0,857787 | 0,147755 | 2 166 |
| Q18 | Top-3 | 2/2 | 2/3 | 1/3 | 0,860314 | 0,156394 | 2 095 |
| Q18 | Top-10 | 2/2 | 2/3 | 2/10 | 0,851525 | 0,152796 | 7 559 |
| Q18 | MMR-3 | 2/2 | 0/3 | 0/3 | 0,856092 | 0,158577 | 2 151 |
| Q19 | Top-3 | 0/2 | 0/3 | 0/3 | 0,870899 | 0,079521 | 2 516 |
| Q19 | Top-10 | 2/2 | 3/3 | 2/10 | 0,859964 | 0,127778 | 9 361 |
| Q19 | MMR-3 | 0/2 | 0/3 | 0/3 | 0,860082 | 0,135968 | 2 522 |

## Passages retenus par MMR

| Question | Choix MMR | Rang Top-10 | Chunk ID | Titre | Cosinus question |
|---|---:|---:|---|---|---:|
| Q17 | 1 | 1 | S3:929565:000029 | Régression logistique | 0,868003 |
| Q17 | 2 | 7 | S3:93911:000063 | Régression linéaire | 0,849032 |
| Q17 | 3 | 5 | S3:93911:000001 | Régression linéaire | 0,856327 |
| Q18 | 1 | 1 | S3:301082:000026 | Machine à vecteurs de support | 0,861087 |
| Q18 | 2 | 8 | S3:5031907:000019 | K-moyennes | 0,846359 |
| Q18 | 3 | 2 | S3:1103016:000008 | Méthode des k plus proches voisins | 0,860830 |
| Q19 | 1 | 1 | S3:31947:000038 | Apprentissage automatique | 0,876314 |
| Q19 | 2 | 10 | S3:1682503:000021 | Apprentissage non supervisé | 0,850836 |
| Q19 | 3 | 8 | S3:1682503:000018 | Apprentissage non supervisé | 0,853096 |

## Inspection des informations nécessaires

### Q17 — régression linéaire et logistique

Top-3 contient la définition de la régression logistique, au rang 2, mais pas
celle de la régression linéaire. Top-10 retrouve cette dernière au rang 5 : les
deux définitions sont présentes. MMR retient les rangs 1, 7 et 5. Il récupère la
définition linéaire mais élimine la définition logistique. Le rang 1 concerne la
variante polytomique ; le rang 7 est principalement bibliographique. Malgré deux
documents cibles représentés et une diversité supérieure, la comparaison des
définitions reste incomplète : le rôle principalement binaire de la logistique
n'est plus fourni explicitement.

### Q18 — vote k-NN et marge SVM

Top-3 contient le vote majoritaire k-NN au rang 2, expliqué dans une discussion
des classes asymétriques, et la définition/maximisation de la marge au rang 3.
Les deux informations nécessaires sont présentes. Top-10 conserve ces éléments
et ajoute au rang 10 une formulation directe de la règle majoritaire k-NN.
La référence annotée R020 reste absente, d'où une couverture positionnelle de
2/3 malgré la présence d'une information équivalente.

MMR retient les rangs 1, 8 et 2 : réglage/multiclasse SVM, bibliographie
K-moyennes, vote k-NN. **La maximisation de marge est perdue.** Les deux documents
cibles sont présents, mais aucune référence annotée n'est couverte. Cela ne
signifie pas absence de toute information utile : le vote majoritaire demeure.
La bibliothèque de liens K-moyennes augmente la diversité sans compléter la
réponse attendue.

### Q19 — inspiration biologique et couches profondes

Top-3 décrit les couches et la progression de motifs simples à complexes,
mais ne fournit pas l'inspiration biologique. Les documents des références
ne sont pas représentés, ce qui n'efface pas l'information utile sur les couches.
Top-10 contient les représentations hiérarchisées au rang 5 et la définition
de l'inspiration neuronale au rang 6 : la réponse complète est disponible.
MMR retient les rangs 1, 10 et 8, consacrés aux réseaux profonds et à des modèles
non supervisés. La référence au système de Helmholtz n'est pas la définition
de l'inspiration biologique des réseaux neuronaux. L'origine biologique attendue
et l'énoncé explicite des représentations hiérarchisées restent manquants.

## Recommandation et limites

**Top-10 offre la meilleure couverture des informations nécessaires sur ces trois
cas ; MMR-3 à lambda=0,5 ne doit pas remplacer le retrieval de production.**
Sa diversité vectorielle supérieure au Top-3 dans les trois cas ne se traduit
pas par une meilleure couverture factuelle. Il peut privilégier des bibliographies
ou des passages périphériques. Son premier choix conserve aussi les limites du
premier résultat classique. Ce constat concerne ces données et ce lambda ; il ne
prouve pas que toute variante MMR échoue.

Top-10 a un contexte plus volumineux et davantage de bruit. Ces caractères ne sont
pas des tokens API mesurés. Aucun effet sur les réponses Gemini, leur fidélité,
leur coût ou leur latence n'a été évalué. Les scores cosinus ne sont pas des
probabilités. Trois questions diagnostiques connues ne constituent pas un jeu
de test indépendant, et la sélection de deux documents n'est pas une garantie
de couverture de leurs informations essentielles. Une éventuelle sélection
tenant compte des sous-questions constituerait une expérience distincte, à
valider avant intégration. Aucun changement de production n'est appliqué ici.

## Validation technique

Les **7 tests ciblés** passent : diversité MMR, lambda, égalités, absence de doublons,
paramètres invalides, couverture à 50 %, séparation sélection/annotations et
sauvegarde sans écrasement. Les **161 tests du projet** passent avec le réseau
bloqué. Les 9 comparaisons et 48 passages affichés ont été contrôlés, ainsi que
la correspondance CSV/JSON et les empreintes de provenance. Les empreintes de
205 fichiers protégés restent identiques : caches et résultats de génération,
évaluation précédente, vecteurs, index E5/S3, corpus, questions, code de production
et configuration de quotas modifiée préalablement par l'utilisateur.
