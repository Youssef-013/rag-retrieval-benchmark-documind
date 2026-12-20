# Temporisation et reprise Groq

Le pipeline utilise `src/rate_limiting.py`, bibliothèque standard uniquement.
Le prompt, E5/S3, Top-3 et la validation des citations restent inchangés.
Les retries intégrés du SDK restent désactivés (`max_retries=0`) : le limiteur
du projet est le seul responsable des nouvelles tentatives.

## Politique configurable

`configs/generation_rate_limits.json` contient les limites communiquées pour le
compte : RPM=10, RPD=100, TPM=8000, TPD=200000. L'intervalle minimal est 25 secondes
entre les débuts de tentatives, même entre deux questions ou après une erreur.
Il peut être augmenté, jamais abaissé sous 25 secondes.

`max_attempts=3` inclut l'appel initial, soit deux retries au maximum par question
et par invocation. Le backoff est `min(60, 5 * 2**(tentative-1))` secondes par
défaut. Le délai effectif respecte aussi l'intervalle minimal, le budget local
minute, les resets fournisseur et `Retry-After` : le plus contraignant s'applique.
`Retry-After` accepte secondes ou date HTTP ; les resets acceptent par exemple
`2m59.56s`. Les attentes sont découpées en périodes de 60 secondes maximum.
Au-delà de `max_wait_seconds=120` pour une attente, le batch s'arrête sans
réessayer trop tôt ; le délai imposé reste conservé pour la reprise.

La réponse HTTP est obtenue avec `with_raw_response`, puis parsée normalement.
Seuls les nombres issus des headers explicitement autorisés sont retenus :
`retry-after`, `x-ratelimit-{limit,remaining,reset}-{requests,tokens}`.
**Chez Groq, requests correspond au jour (RPD), tokens à la minute (TPM)**,
pas à deux compteurs minute. Les limites, les budgets restants positifs ou nuls
et les resets sont pris en compte. Voir la
[documentation officielle Groq](https://console.groq.com/docs/rate-limits).

## Classification et arrêt

| Code fixe | Traitement |
| --- | --- |
| `rate_limit_rpm` | 429 identifié comme RPM : retry borné |
| `rate_limit_tpm` | 429 identifié comme TPM : reset tokens et retry borné |
| `rate_limit_unknown` | 429 sans précision : pas d'hypothèse RPM/TPM ; retry borné |
| `daily_quota` | RPD/TPD explicite, header journalier épuisé ou budget local atteint : arrêt immédiat |
| `network`, `timeout` | Arrêt par défaut ; retry possible avec `retry_network_errors=true` |
| `citations`, `response` | Aucune nouvelle tentative : validation après l'appel |
| `authentication`, `api` | Arrêt sans retry automatique |
| `rate_limit_wait`, `token_budget`, `rate_limit_state` | Arrêt local avant un nouvel envoi |

Le statut, le corps structuré d'erreur et les headers sont examinés en mémoire
uniquement pour choisir un code fixe. Aucun texte fournisseur brut, clé, en-tête
d'authentification ou réponse HTTP brute n'est enregistré. Une erreur de citation
reste distincte d'un quota et n'est jamais réessayée automatiquement.
Un timeout peut avoir été traité à distance : activer les retries réseau peut
consommer du quota supplémentaire. Le cache ne garantit pas une facturation unique
après une interruption avant sauvegarde, mais empêche de régénérer un succès validé.

## État partagé et tokens

Le même limiteur est partagé entre les instances utilisant le même `cache_dir`.
Son état est écrit atomiquement dans `results/generation/rate_limit_state.json`
**avant chaque tentative** : horodatage, réservation de tokens, compteurs locaux,
délais et budgets numériques serveur. Il persiste donc à une interruption et une
reprise du processus. Le dry-run et les hits de cache ne créent ni ne changent cet
état, ne dorment pas et n'appellent pas le client API.
Utiliser un seul processus batch à la fois ; la synchronisation interne protège
les threads du processus, sans verrou interprocessus.

Les compteurs locaux utilisent des fenêtres glissantes de 60 s et 24 h, une
approximation conservatrice du quota journalier fournisseur. Ils ne connaissent
pas les autres applications de l'organisation ni les appels antérieurs à leur
création ; les headers et les 429 restent l'autorité pour l'état serveur.
L'horloge système sert aux échéances persistantes et doit rester correcte.

Avant l'envoi, une estimation réserve `ceil(octets_UTF8(messages)/3) + 256 +
max_completion_tokens`. **Ce n'est pas le tokenizer GPT-OSS ni une mesure réelle** ;
elle peut sous-estimer ou surestimer le coût. Le quota distant peut donc encore
renvoyer un 429. Si la réservation dépasse le budget minute, le pipeline s'arrête
sans tronquer les chunks ni changer le prompt. À réception, `usage.total_tokens`
remplace la réservation, même pour une réponse rejetée ensuite pour citations.
En absence d'usage ou lors d'un échec, la réservation reste comptée par prudence.

Les nouvelles réponses ajoutent `rate_limit.attempts`, `wait_seconds` et la
politique utilisée. `generation_seconds` exclut l'attente et cumule le temps des
appels API de cette question, y compris les tentatives échouées. Cela diffère de
l'ancienne mesure à tentative unique ; les anciennes valeurs restent intactes.
`usage` reste celui de la réponse reçue, pas une estimation du coût total des
tentatives échouées. Aucun coût financier n'est inventé.

## Identités et caches préservés

L'identité actuelle inclut le code du limiteur. La politique opérationnelle est
enregistrée dans chaque nouvelle réponse, mais reste hors de la clé de cache :
changer le nombre de tentatives ne doit pas régénérer une réponse validée.
Le changement de code crée un nouveau journal ; les anciens restent conservés.
Deux implémentations historiques auditées restent explicitement compatibles :
v1 `c50d977eee26fccbca6eceaa602757174169efb21c47bcc8c7c0780426ff5a68`
et v2 `e4e85631f2217570e6e21f6b78f82c70222f2c30a9212738f0b034aacd76f331`.
Les paramètres, SDK, questions, données et autres artefacts doivent être exactement
identiques. Nom du cache, empreinte et citations sont revérifiés ; une corruption
bloque. Les réponses conservent leurs prompts, dates et hashes originaux.
`cache_compatibility=previous_implementation` distingue cette réutilisation ;
`reused_previous_prompt` n'est vrai que si la version du prompt diffère réellement.
Une ancienne réponse ne reçoit pas rétroactivement de mesures de temporisation.

## Commandes et validation

```powershell
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m src.generation_batch --dry-run --limit 20 --resume
```

Pour une reprise réelle ultérieure, autorisée explicitement par l'utilisateur,
la commande reste `python -m src.generation_batch --live --limit 20 --resume`
dans l'environnement du projet, avec `GROQ_API_KEY` déjà définie. Ne pas supprimer
les caches, journaux ou l'état du limiteur pour contourner une limite.

Les tests de temporisation utilisent une horloge simulée et des réponses synthétiques,
sans attente réelle ni réseau. Ils vérifient notamment intervalle, Retry-After,
reset TPM, quota journalier, backoff, interruption, sauvegarde et reprise sans doublon.
Les 142 tests du projet ont réussi, y compris un test du SDK installé avec un
transport HTTP simulé. Aucun appel Groq réel n'a été réalisé.
Le dry-run des 20 questions a réutilisé les sept réponses déjà validées et
préparé treize previews. Les 40 fichiers suivis avant modification (réponses,
journaux et annotations) sont restés identiques ; aucun état de quota réel n'a
été créé. La reprise des sept succès a aussi été vérifiée avec retrieval,
temporisation et complétion interdits, sans charger de modèle.
