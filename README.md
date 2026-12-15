# TicketSense — Classification et orientation automatique des tickets de support

**TicketSense** est un mini-projet de NLP (traitement automatique du langage naturel) qui analyse
automatiquement le contenu des tickets de support afin d'aider à leur traitement et à leur
orientation.

Lorsqu'un ticket est soumis, il faut comprendre le problème, identifier le service compétent et
estimer sa priorité. Cette classification manuelle prend du temps et peut entraîner des erreurs
d'orientation. TicketSense étudie des modèles capables de prédire ces informations à partir du
texte du ticket.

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

La tâche de **Sentiment Analysis n'est pas retenue**, car le dataset utilisé ne fournit pas de
sentiment annoté.

## Dataset

- **Nom :** Multilingual Customer Support Tickets (Kaggle).
- **Auteur :** Tobias Bueck.
- **Version ciblée :** 5.2.
- **Fichier ciblé :** `aa_dataset-tickets-multi-lang-5-2-50-version.csv`.
- **Taille annoncée :** environ 28 587 tickets, langues anglais et allemand.
- **Champs utiles :** `subject`, `body`, `type`, `queue`, `priority`, `language`.
- **Source :** https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets

Le projet pourra se limiter aux tickets en anglais pour réduire la variabilité linguistique.

> **Limite connue :** ce dataset est présenté dans des travaux secondaires comme
> généré/synthétique plutôt que comme un historique réel de tickets. Il reste exploitable pour une
> expérimentation académique, mais cela limite la généralisation des résultats à un vrai service
> client.

## Approches envisagées

- **Baseline Machine Learning :** TF-IDF + Logistic Regression, entraînée séparément pour chacune
  des trois tâches.
- **Deep Learning :** DistilBERT fine-tuné avec PyTorch. Une piste multi-tâches (un encodeur
  partagé + trois têtes de classification) sera étudiée et comparée à des modèles séparés.

**Bibliothèques envisagées :** Python, Pandas, NumPy, Scikit-learn, PyTorch, Hugging Face
Transformers, Matplotlib/Seaborn.

## Évaluation

Les modèles seront comparés sur les mêmes partitions, tâche par tâche, avec les métriques suivantes :

- Accuracy, Precision, Recall ;
- **Macro-F1** (important si les classes sont déséquilibrées) ;
- matrices de confusion.

## Démonstration envisagée

Une petite application **Streamlit** permettra de saisir un ticket, lancer l'analyse, puis
visualiser le type, la file/département et la priorité prédits. Il s'agit d'une démonstration des
modèles, pas d'un système complet de gestion de tickets.

## Télécharger le dataset

Le fichier de données n'est **pas** versionné dans ce dépôt (voir `.gitignore`). Pour le
télécharger :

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

## Règles de travail

- Ne pas entraîner de modèle avant d'avoir validé la qualité des données et le protocole de
  séparation.
- Ne jamais utiliser `answer` comme entrée du modèle.
- Ne pas présenter les labels de priorité comme une vérité métier universelle.
- Ne pas annoncer de résultats avant d'avoir effectué les expériences.
