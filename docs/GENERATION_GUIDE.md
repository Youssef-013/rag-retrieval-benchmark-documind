# Génération RAG — Gemini Developer API Free Tier

Le fournisseur unique est `gemini`, configuré dans `configs/generation.json`,
avec `gemini-3.5-flash-lite`, température 0,2, top_p=1 et maximum 2048 tokens de
sortie. Le SDK officiel est `google-genai==1.75.0`, compatible avec Python 3.10.
Sa nouvelle installation a ajouté uniquement ses dépendances manquantes.

## Modèle et périmètre gratuit

Le [modèle](https://aistudio.google.com/docs/models/gemini-3.5-flash-lite) est
adapté aux réponses textuelles courtes. La
[tarification actuelle](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)
indique entrée et sortie gratuites dans le Free Tier. La vérification est
strictement documentaire : aucun appel n'a confirmé l'accès du compte.
Choisir un projet Free Tier dans Google AI Studio, sans activation de facturation.
Une clé API ne permet pas au programme de prouver le niveau de facturation ; il
n'existe pas d'option SDK forçant un projet payant à devenir gratuit.
Aucun fallback, Vertex AI, grounding, outil externe, cache serveur payant ou API
Batch distante n'est utilisé. Le batch du projet est une boucle locale de requêtes
`generate_content` normales. Les conditions du Free Tier prévoient l'utilisation
possible du contenu pour améliorer les produits : ne pas envoyer de secrets.

## Architecture

1. Charger la configuration et `.env` sans afficher la clé.
2. Calculer l'identité et rechercher un cache Gemini strictement compatible.
3. Sinon ouvrir le retrieval existant E5/S3, K=3, cache local, CPU et `query: `.
4. Transmettre uniquement question et passages/sources, pas la réponse de référence.
5. Construire `system_instruction` et le contenu JSON de la question.
6. Appeler `client.models.generate_content` uniquement avec `--live`.
7. Valider la réponse et sauvegarder immédiatement ses champs autorisés.

Le retriever/index et E5 sont conservés par l'instance `Generator`. Aucun chunk
n'est réencodé, aucun index n'est reconstruit. `make_client` fournit explicitement
la clé, `vertexai=False`, un timeout en millisecondes et une seule tentative SDK.
Le limiteur du projet gère seul les retries bornés. Les appels de fonctions
automatiques sont désactivés et la liste d'outils est vide.

## Citations et sorties refusées

Le prompt actif est la **version 5**. Il demande d'examiner séparément chaque
composante de la question et impose de combiner les informations complémentaires :
leur répartition entre plusieurs passages ne justifie pas à elle seule une abstention.
Le modèle doit réunir les informations de plusieurs passages
pour construire une synthèse citée lorsque tous les éléments indispensables sont
présents. Une information peut être portée par une explication, un exemple ou une
limitation ; aucun passage ne doit nécessairement contenir toute la réponse.
L'abstention est réservée à l'absence réelle d'une information indispensable dans
l'ensemble du contexte. Les connaissances externes restent interdites. Cette
instruction vise notamment les comparaisons comme Q18 ; son efficacité n'a pas
été mesurée par un nouvel appel Gemini. Le validateur de citations est inchangé.

Chaque affirmation doit être suivie d'une citation exacte `[S1]`, `[S2]` ou `[S3]`
présente dans la liste réellement disponible. Plusieurs citations s'écrivent
`[S1] [S2]`. Les formats `[1]`, `(Source 1)` et `[S1, S2]` sont interdits par le
prompt. Un exemple fictif de forme est explicitement exclu des connaissances.
Le validateur exige au moins un label reconnu et refuse tout label reconnu
inexistant. Il déduplique dans l'ordre des sources. Il n'évalue pas le soutien
sémantique de chaque fait ni toutes les notations libres mêlées à un label valide.
La relecture humaine reste nécessaire.

La seule exception sans citation est la réponse exacte :
« Le contexte fourni est insuffisant pour répondre à cette question. »
Sans passage, elle est produite localement sans API. Une sortie bloquée, vide,
tronquée ou dont la terminaison n'est pas `STOP` est refusée. Les parties marquées
comme raisonnement ne constituent pas une réponse et ne sont pas sauvegardées.
Une erreur de citation ne déclenche jamais de retry automatique.

## Clé locale

`.env.example` contient seulement `GEMINI_API_KEY=YOUR_GEMINI_API_KEY`.
Le fichier `.env`, ignoré par Git, doit être renseigné une seule fois. Une valeur
non vide de l'environnement est prioritaire ; le placeholder n'est pas une clé.
Le chargeur standard-library n'exporte aucune autre variable, ne fait ni
interpolation ni exécution, accepte les guillemets simples/doubles et refuse les
définitions en double. Aucun header d'authentification, credential ou objet SDK
brut n'est affiché ou enregistré. Les erreurs sont des messages fixes.

## Cache, latences et usage

Les caches sont `results/generation/gemini/<identité>.response.json`.
L'identité associe provider, modèle, prompt v5, paramètres, SDK, code, configuration
et empreintes du corpus/chunks/embeddings/index. `.env` et la clé sont exclus.
Le contenu est lui-même vérifié par empreinte. Un cache altéré bloque sans
régénération payante implicite. Aucun ancien fournisseur n'est accepté, aucune
migration de réponse ou réécriture de provenance n'est effectuée.

Les réponses, prompts enregistrés, journaux et grilles v3 et v4 restent intégralement
à leur emplacement d'origine. Le changement de version, de code et de configuration
produit de nouvelles identités de réponse et de batch : aucune réponse v3 ou v4, y compris
une abstention, n'est réutilisée comme réponse v5. Un ancien enregistrement reste
vérifiable avec `load_record(path, record["identity"])`, sans appel API ; cela ne
le rend pas compatible avec l'identité active. La génération accepte uniquement
la version 5. `--resume` reprend le lot de l'identité courante, pas les lots v3 ou v4.
Changer de version ne lance aucun appel, mais une future exécution `--live` peut
générer de nouvelles réponses pour les questions déjà traitées en v3 ou v4. Il ne faut
ni supprimer les archives ni recopier leurs réponses sous une identité v5.

Les enregistrements conservent question, réponse, sources, citations, modèles
demandé/renvoyé, paramètres, date UTC, latences et tokens fournis par Gemini.
`usage=null` si ces derniers manquent. Les tokens de raisonnement sont comptés
séparément lorsqu'ils sont fournis, mais leur texte n'est jamais enregistré.
`retrieval_seconds` inclut chargement local initial, encodage de la question et
FAISS ; ce n'est pas le temps FAISS seul du benchmark. `generation_seconds`
cumule les tentatives API, hors attente (`rate_limit.wait_seconds`). Les durées
relues restent celles de l'appel initial, sans nouvelle consommation API.

## Commandes manuelles

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m src.generation --question "Comment fonctionne une forêt aléatoire ?" --show-passages
# Autorisation explicite de génération, après configuration de .env :
.\.venv\Scripts\python.exe -m src.generation --question "Comment fonctionne une forêt aléatoire ?" --live --show-passages
```

Un export facultatif `--output chemin.json` n'écrase pas un fichier différent.
Les tests utilisent mocks, fichiers temporaires et transport HTTP simulé ;
aucun appel réel n'a été effectué pour la migration.
Voir [batch et grille humaine](GENERATION_BATCH.md) et [quotas](RATE_LIMITING.md).
