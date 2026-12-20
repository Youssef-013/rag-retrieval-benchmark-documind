# Quotas et temporisation — Gemini API Free Tier

`src/rate_limiting.py` utilise uniquement la bibliothèque standard. Les paramètres
locaux sont dans `configs/generation_rate_limits.json` : 5 RPM, 10 000 tokens
entrants/minute, 20 tentatives/jour, intervalle 13 s et aucun budget TPD présumé.
**Ce sont des plafonds locaux conservateurs, pas des quotas Google vérifiés.**
Consulter les [limites du projet dans AI Studio](https://aistudio.google.com/rate-limit)
et ajuster ces valeurs avant une exécution réelle. Aucune valeur d'un ancien
fournisseur n'est conservée comme quota Gemini.

La [documentation officielle](https://aistudio.google.com/docs/rate-limits)
indique que les limites dépendent du projet/modèle, que TPM concerne les tokens
entrants et que RPD se réinitialise à minuit heure du Pacifique. Les compteurs
locaux utilisent des fenêtres glissantes 60 s et 24 h, plus conservatrices que
ce reset journalier. Ils ignorent les autres applications du même projet ;
l'absence de 429 ne peut être garantie.

## Gestion des erreurs

Le SDK n'effectue qu'une tentative. Le limiteur du projet gère les retries :
`max_attempts=3` inclut l'appel initial ; backoff `min(60, 5*2**(tentative-1))`.
Le délai respecte aussi l'intervalle minimal, la fenêtre RPM/TPM et les délais
serveur. `Retry-After` (secondes ou date HTTP) et les détails structurés
`google.rpc.RetryInfo.retryDelay` sont combinés en prenant le maximum.
Aucun header spécifique à un autre service n'est interprété.

`google.rpc.QuotaFailure` et les identifiants de quotas distinguent :

| Code | Traitement |
| --- | --- |
| `rate_limit_rpm` / `rate_limit_tpm` | Plafond minute identifié : retry borné |
| `rate_limit_unknown` | 429 non précisé : aucun type inventé, retry borné |
| `daily_quota` | Quota journalier identifié : arrêt sans retry |
| `quota_exhausted` | Quota nul / Free Tier indisponible : arrêt sans retry |
| `network`, `timeout` | Arrêt par défaut ; retries seulement si activés explicitement |
| `authentication`, `api`, `citations`, `response` | Pas de retry automatique |
| `rate_limit_wait`, `rate_limit_state`, `token_budget` | Arrêt local avant un nouvel envoi |

Une attente supérieure à `max_wait_seconds=120` arrête le lot au lieu de relancer
avant le délai imposé. Les attentes sont découpées en périodes de 60 s maximum.
Une erreur journalier/quota nul conserve une échéance conservatrice de 24 h.
Ne pas effacer cet état pour contourner une restriction. Vérifier le projet dans
AI Studio et reprendre seulement après rétablissement du quota gratuit.

## État et tokens

Le limiteur est partagé entre les instances du processus pour le même cache.
`results/generation/gemini/rate_limit_state.json` est écrit atomiquement avant
chaque tentative : date, réservation, délais et IDs techniques seulement.
L'état survit aux interruptions. Il ne contient ni clé, question, corps d'erreur
ou headers bruts. Un état invalide bloque sans être remis à zéro automatiquement.
Utiliser un seul processus batch à la fois ; aucun verrou interprocessus.
L'horloge système doit rester correcte.

La réservation d'entrée `ceil(octets_UTF8(messages)/3)+256` est une **estimation**,
pas le tokenizer Gemini. Elle est remplacée par `usage_metadata.prompt_token_count`
si fourni, même lorsque la réponse est ensuite rejetée pour citations. Sans mesure
ou lors d'un échec, la réservation reste comptée par prudence. Le maximum de sortie
n'est pas compté dans TPM d'entrée. Un prompt estimé trop grand bloque sans modifier
les chunks. Les erreurs SDK sont examinées seulement en mémoire pour extraire
un code et un délai numérique ; leurs messages ne sont jamais enregistrés.

Les réponses conservent `rate_limit.attempts`, `wait_seconds` et la politique.
`generation_seconds` cumule le temps actif des tentatives API, hors attentes.
Les tokens de la réponse reçue n'estiment pas le coût des tentatives échouées.
Aucune mesure Gemini réelle n'est disponible tant qu'un utilisateur n'a pas lancé
`--live`. Une reprise en cache n'appelle pas le limiteur et ne consomme pas d'API.

La politique de transport reste hors de la clé de cache : changer un nombre de
retries ne doit pas invalider une réponse. L'identité des réponses inclut néanmoins
le code de génération, du limiteur, le modèle, le SDK et les artefacts nécessaires.
Les archives historiques ne sont jamais considérées comme des caches Gemini.

## Vérification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -m src.generation_batch --dry-run --limit 20 --resume
```

Les tests utilisent horloge, transport HTTP et réponses simulés. Ils couvrent
429, Retry-After, RetryInfo, quotas journaliers/nuls, backoff, interruption,
absence de doublon, cache et protection des secrets. Aucun appel API réel.
