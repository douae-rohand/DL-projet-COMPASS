# Formats des fichiers — COMPASS

## A) Données préparées

Fichiers : `data/train.csv`, `data/val.csv`, `data/test.csv` — encodage **UTF-8**, tickets en **anglais**.

| Colonne | Type | Description |
|---|---|---|
| `id` | entier | Identifiant unique du ticket |
| `text` | texte | `subject` + espace + `body` |
| `type` | texte | `Incident` \| `Request` \| `Problem` \| `Change` |
| `queue` | texte | `Technical Support` \| `Product Support` \| `Customer Service` \| `IT Support` \| `Billing and Payments` \| `Returns and Exchanges` \| `Service Outages and Maintenance` \| `Sales and Pre-Sales` \| `Human Resources` \| `General Inquiry` |
| `priority` | texte | `low` \| `medium` \| `high` |
| `version` | entier | `51` \| `52` \| `400` |

## B) Résultats d'évaluation

Un CSV par **modèle** et par **cible**, dans `results/`. Chaque modèle range ses fichiers dans son propre sous-dossier : la baseline ML (`src/baseline.py`) écrit dans `results/baseline/`.

| Colonne | Type | Description |
|---|---|---|
| `id` | entier | Même `id` que dans le fichier de données évalué |
| `y_true` | texte | Vraie classe |
| `y_pred` | texte | Classe prédite |
| `confidence` | décimal | Probabilité de la classe prédite, entre 0 et 1 |

Nom des fichiers : `<split>_<modele>_<cible>.csv` (ex. `val_distilbert_queue.csv`).

## C) Inférence

`predict(subject, body)` renvoie, pour `type`, `queue` et `priority`, la **classe prédite** et sa **confiance**.
