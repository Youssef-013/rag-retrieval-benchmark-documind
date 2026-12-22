# DocuMind — Évaluation finale assistée de l'exercice 8

## Conformité et population étudiée

Les pages 8–9 de `Projet_RAG.pdf`, exercice 8, demandent le pipeline Top-3,
une réponse avec sources, et l'analyse de la correction, fidélité, informations
inventées, pertinence et concision, sur les mêmes questions pour les différentes
configurations. Les notions RAGAS sont proposées, non imposées. Aucun score RAGAS
n'a été fabriqué : l'analyse s'appuie sur une relecture assistée explicite.

Population principale figée : **20 questions approuvées, Gemini
gemini-3.5-flash-lite, prompt v3, E5/S3/Top-3**, batch
`e343a6d1eea005c982045b54966be43fdc7bb84d5b1581f4d51c6cc78077e03a`.
Le lecteur vérifie le journal et ses empreintes, chaque réponse et ses sources,
le corpus, l'alignement avec les chunks et le contenu réellement transmis.
Il ne charge pas la configuration active v5 ni `.env`, n'utilise pas de modèle,
ne recherche pas dans FAISS et ne contacte aucun service.

## Évaluation assistée et validation humaine

Codex a relu chaque question, référence, réponse et les trois contextes exacts.
Les notes sont des **jugements assistés, non une validation humaine**. Le script
ne produit pas de jugement sémantique à partir de mots-clés : il vérifie puis
agrège les vingt appréciations explicites de `assisted_review.json`, datées du
21 décembre 2026. Ce fichier conserve le hash de chaque réponse, les motifs
de la note et des citations exactes du contexte. Le dossier complet permet
la relecture de toutes les preuves.

La validation humaine des réponses reste **pending**, avec nom et date vides.
Les anciennes grilles sont intactes. L'approbation du Ground Truth concerne
les références de l'exercice 5, pas les jugements de génération. Une confirmation
par l'étudiant, ou mieux un second évaluateur, reste nécessaire.

Sept critères sur 0–2, indépendants mais partiellement corrélés :

| Critère | 0 | 1 | 2 |
|---|---|---|---|
| Exactitude | Erreur majeure ou aucune réponse substantielle | Erreur mineure | Affirmations correctes |
| Complétude | Aucune réponse substantielle | Élément essentiel omis | Éléments essentiels présents |
| Fidélité | Affirmations non soutenues/contradictoires | Soutien partiel | Soutien par le contexte transmis |
| Pertinence | Hors sujet ou abstention malgré contexte suffisant | Partiel ou abstention prudente | Directement adapté |
| Citations | Absentes/erronées sur les faits | Soutien incomplet | Citations soutenant les faits associés |
| Hallucinations | Invention majeure | Ajout mineur non soutenu | Aucun ajout non soutenu repéré |
| Concision | Digressions majeures | Répétition/détail dispensable | Formulation compacte et utile |

**Hallucinations=2 est favorable**, et ne désigne pas un taux d'hallucinations.
Pour les abstentions, exactitude et complétude sont notées 0 comme échec de
réponse, sans imputer une erreur factuelle. Fidélité factuelle, citations et
hallucinations sont N/A, exclues des moyennes ; pertinence et concision restent
évaluables. Chaque moyenne utilise son propre effectif, affiché dans les CSV
et les figures. Aucun score global pondéré n'est ajouté. Le barème historique
à cinq critères reste inchangé ; la présente extension n'en réécrit pas les notes.

## Résultats principaux

**17 réponses / 20, 3 abstentions : taux de réponse 85 %.**

| Critère | Moyenne / 2 | Effectif |
|---|---:|---:|
| Exactitude opérationnelle | 1,70 | 20 |
| Complétude | 1,55 | 20 |
| Fidélité | 2,00 | 17 |
| Pertinence | 1,70 | 20 |
| Citations | 2,00 | 17 |
| Aucun ajout non soutenu repéré | 2,00 | 17 |
| Concision | 1,80 | 20 |

Ces notes assistées favorables sur 17 réponses ne prouvent pas que le modèle
n'hallucine jamais. Le juge a accès à la référence et à tout le contexte, et
ses décisions restent discutables. Les omissions retenues concernent notamment
Q02 (absence de programmation explicite), Q16 (données non étiquetées), Q20
(politique, interaction, récompenses et pénalités). La référence comprend aussi
des précisions non indispensables à certaines questions : Q09 identifie bien
les deux phases malgré l'omission de la formulation en optimisation. Q06 et Q10
répètent des éléments ; Q01 et Q15 contiennent un détail dispensable.

| Catégorie | Réponses | Exactitude / 2 | Complétude / 2 | Tokens totaux |
|---|---:|---:|---:|---:|
| Définition | 5/5 | 2,00 | 1,80 | 10 576 |
| Fonctionnement | 5/5 | 2,00 | 2,00 | 9 941 |
| Information précise | 5/5 | 2,00 | 2,00 | 9 593 |
| Combinaison d'informations | 2/5 | 0,80 | 0,40 | 9 703 |

## Abstentions Q17–Q19

- **Q17 : couverture du retrieval incomplète.** Le contexte définit la logistique
  (S2) mais pas la régression linéaire. L'abstention protège contre l'invention,
  sans satisfaire la demande de comparaison.
- **Q18 : échec de synthèse malgré les preuves.** S2 décrit le vote majoritaire
  k-NN et S3 définit puis maximise la marge SVM. Le JSON contient la phrase
  d'abstention réellement retournée par Gemini, avec terminaison STOP. Le code
  reconnaît cette phrase ; il ne la substitue pas à une réponse correcte.
  La cause interne du choix du modèle n'est pas enregistrée. Les refus v4 et v5
  complémentaires ne démontrent pas une amélioration par le prompt.
- **Q19 : couverture du retrieval incomplète.** Les couches et motifs sont
  présents, mais pas la définition explicite de l'inspiration biologique.

Une référence annotée non recouverte peut avoir un équivalent sémantique ailleurs
dans le contexte, comme le vote k-NN de Q18. Ne pas confondre couverture source,
statut technique `generated` et complétude réelle de la réponse.

## Temps et consommation

| Composante | Somme | Moyenne sur 20 |
|---|---:|---:|
| Retrieval sauvegardé | 22,338 s | 1,117 s |
| API active | 31,189 s | 1,559 s |
| Attente du limiteur | 236,145 s | 11,807 s |
| Somme des composantes observées | 289,673 s | 14,484 s |
| Tokens d'entrée | 38 630 | 1 931,50 |
| Tokens de sortie | 1 183 | 59,15 |
| Tokens totaux API | 39 813 | 1 990,65 |

La somme temporelle n'est **pas le temps mur complet** : écritures et autres
intervalles ne sont pas tous instrumentés. Le retrieval comprend chargement et
encodage de question ; il ne correspond pas au seul temps de recherche FAISS.
L'attente est séparée des appels actifs. Les grandes durées initiales ne permettent
pas d'inférer une difficulté des questions ni d'isoler une cause matérielle.
Les tokens de raisonnement ne sont pas fournis : N/A, pas zéro. Le total API est
conservé tel quel ; aucune facturation ni consommation nouvelle n'est estimée.

## Expériences complémentaires, hors agrégat principal

| Variante | Sauvegardes disponibles | Constat et limite |
|---|---|---|
| E5/W2 | Aucune réponse Gemini trouvée | Exercice 6 : 20 recherches K=5, P@5=0,23, R@5=0,85, MRR=0,791667 ; pas une mesure de génération Top-3 |
| S3/v4 puis v5/Top-3 | Une réponse Q18 par version | Abstention dans les deux cas ; une seule question diagnostique |
| W3/v5/Top-3 | Q17, Q18, Q19 | Deux abstentions ; Q19 répond sur les couches mais omet l'inspiration biologique |
| S3/v5/Top-10 | Deux exécutions Q18 | Dix sources réellement transmises, deux abstentions ; une question, deux historiques de code, pas deux cas indépendants |
| Top-10 → MMR-3 | Trois diagnostics de retrieval sauvegardés | Lambda=0,5, sans génération : diversité accrue mais informations essentielles perdues |

W3/Q17 a les deux définitions dans S1/S3 malgré le refus ; W3/Q18 ne contient
que des passages SVM, sans vote k-NN. W3/Q19 n'est pas une réponse complète au
seul motif que son statut est `generated`. Pour MMR, voir les résultats
`results/adaptive_retrieval/summary.csv` : aucun nouveau classement n'a été calculé.
Les ensembles de questions, prompts, codes et nombres de passages diffèrent :
aucun classement causal des pipelines de génération ne peut être établi.
Le protocole comparatif du sujet reste donc **incomplet pour les variantes**,
sans fabriquer les réponses manquantes ni appeler une API pour le compléter.

## Livrables et vérification

- `results/exercise8/assisted_review.json` : jugements assistés et preuves.
- `answer_evaluation.csv` : 20 lignes, sept critères, provenance, temps et tokens.
- `evaluation_summary.csv` : global et quatre catégories, effectifs et moyennes.
- `complementary_results.csv` : chaque essai complémentaire disponible séparément.
- `evidence_dossier.json` : références, réponses et contextes exacts pour relecture.
- `provenance.json` : empreintes du sujet, journal, réponses, annotations et code.
- `figures/` : quatre PNG portables, intégrés dans `notebooks/08_generation.ipynb`.

```powershell
$env:PYTHONUTF8 = '1'
# Vérification et agrégation des seules sauvegardes ; aucun modèle ni réseau.
.\.venv\Scripts\python.exe -B -m src.generation_evaluation
.\.venv\Scripts\python.exe -B scripts/run_evaluation_notebook.py --notebook 08_generation
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -q
```

Ces commandes ne réécrivent que les dérivés de cette évaluation et le notebook,
jamais les caches, journaux, réponses ou anciennes grilles humaines.

Validation exécutée : **172 tests réussis hors réseau**, dont six nouveaux tests
d'intégrité, barème, agrégation et graphiques ; six cellules du notebook exécutées
avec quatre PNG intégrés, sans erreur. Les empreintes des **178 fichiers
préexistants protégés** sont identiques avant/après ; voir
`results/exercise8/integrity_check.json`. Aucune validation humaine n'a été simulée.
