# COMPASS - Intelligent Support Ticket Classification and Routing

**COMPASS** est un mini-projet de NLP (traitement automatique du langage naturel) qui analyse automatiquement le contenu des tickets de support afin d'aider à leur traitement et à leur orientation.

Lorsqu'un ticket est soumis, il faut comprendre le problème, identifier le service compétent et estimer sa priorité. Cette classification manuelle prend du temps et peut entraîner des erreurs d'orientation. COMPASS étudie des modèles capables de prédire ces informations à partir du texte du ticket.

## Problématique

> Dans quelle mesure des modèles de Machine Learning et de Deep Learning peuvent-ils exploiter le
> contenu textuel d'un ticket de support pour en prédire automatiquement le type, le département
> destinataire et le niveau de priorité ?

## Périmètre : trois tâches de classification

Les trois tâches prennent en entrée le sujet et la description du ticket (`subject` + `body`).

| Tâche | Prédiction | Variable cible |
|---|---|---|
| **Ticket Type Classification** | nature/catégorie du ticket | `type` |
| **Department Routing** | département/file de support destinataire | `queue` |
| **Priority Classification** | niveau de priorité | `priority` |

### Tâche 1 - Ticket Type Classification

- **Entrée :** `subject` + `body`.
- **Sortie :** `type` (4 classes) : Incident, Request, Problem, Change.
- **Objectif :** identifier la nature de la demande.

### Tâche 2 - Department Routing

- **Entrée :** `subject` + `body`.
- **Sortie :** `queue` (10 classes) : Technical Support, Product Support, Customer Service, IT Support, Billing and Payments, Returns and Exchanges, Service Outages and Maintenance, Sales and Pre-Sales, Human Resources, General Inquiry.
- **Objectif :** orienter le ticket vers l'équipe appropriée.

### Tâche 3 - Priority Classification

- **Entrée :** `subject` + `body`.
- **Sortie :** `priority` (3 classes) : low, medium, high.
- **Objectif :** identifier les tickets prioritaires.

## Dataset

- **Nom :** Multilingual Customer Support Tickets (Kaggle).
- **Auteur :** Tobias Bueck.
- **Version ciblée :** 5.2.
- **Fichier ciblé :** `aa_dataset-tickets-multi-lang-5-2-50-version.csv`.
- **Taille annoncée :** environ 28 587 tickets, langues anglais et allemand.
- **Champs utiles :** `subject`, `body`, `type`, `queue`, `priority`, `language`.
- **Source :** https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets
- **Licence :** CC BY 4.0 (attribution obligatoire).
- **Périmètre :** tickets en anglais, afin de réduire la variabilité linguistique.

## Télécharger le dataset

Le fichier de données n'est **pas** versionné dans ce dépôt (voir `.gitignore`). Pour le télécharger :

1. Se rendre sur la page Kaggle du dataset :
   https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets
2. Descendre à la section **Files** et repérer la version **5.2**.
3. Télécharger le fichier `aa_dataset-tickets-multi-lang-5-2-50-version.csv`.
4. Créer un dossier `data/` à la racine du projet s'il n'existe pas, puis y placer le fichier :

   ```
   DL project/
   └── data/
       └── aa_dataset-tickets-multi-lang-5-2-50-version.csv
   ```

Le chemin attendu est donc `data/aa_dataset-tickets-multi-lang-5-2-50-version.csv`.

> Alternative via l'API Kaggle (si le CLI `kaggle` est configuré) :
>
> ```powershell
> kaggle datasets download -d tobiasbueck/multilingual-customer-support-tickets -p data
> ```

## Approches envisagées

- **Baseline Machine Learning :** TF-IDF + Logistic Regression, entraînée séparément pour chacune
  des trois tâches.
- **Deep Learning :** DistilBERT fine-tuné avec PyTorch.

**Bibliothèques envisagées :** Python, Pandas, NumPy, Scikit-learn, PyTorch, Hugging Face Transformers, Matplotlib/Seaborn.

## Évaluation

Les modèles seront comparés sur les mêmes partitions, tâche par tâche, avec les métriques suivantes :

- Accuracy, Precision, Recall ;
- **Macro-F1** (important si les classes sont déséquilibrées) ;
- matrices de confusion.

## Démonstration envisagée

Une petite application **Streamlit** permettra de saisir un ticket, lancer l'analyse, puis visualiser le type, la file/département et la priorité prédits. Il s'agit d'une démonstration des modèles, pas d'un système complet de gestion de tickets.

## Structure du dépôt

```
COMPASS/
├── app/         application de démonstration — à compléter
├── data/         dataset (non versionné, sauf .gitkeep)
├── docs/         documentation (formats.md)
├── models/       modèles entraînés (non versionnés, sauf .gitkeep)
├── notebooks/    notebooks d'exploration (01_audit_dataset, 01_choix_dataset)
├── results/      résultats d'évaluation
├── src/          code source — à compléter
├── README.md
└── .gitignore
```

## Installation et lancement

- **Dépendances :** Les notebooks utilisent `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn` et `huggingface_hub`.

  ```bash
  pip install -r requirements.txt
  ```
- **Lancement (ce qui fonctionne aujourd'hui) :** placer le CSV dans `data/`, puis exécuter les
  notebooks de `notebooks/` dans l'ordre.
- **Préparation des données (Phase 2) :** générer les partitions train / val / test
  (nettoyage + découpage groupé sans fuite) :

  ```bash
  python src/prepare_data.py
  ```

  Le script écrit `data/train.csv`, `data/val.csv` et `data/test.csv` (non versionnés).
- Les pipelines d'entraînement et l'application de démonstration ne sont pas encore réalisés - à compléter.

## Équipe

- Douae Rohand
- Moeniss Douae
- Ameziane Oumaima
