# TicketSense — Intelligent Support Ticket Classification and Routing

## 1. Présentation du projet

**TicketSense** est un mini-projet de traitement automatique du langage naturel (NLP) qui vise à analyser automatiquement le contenu des tickets de support afin d'aider à leur traitement et à leur orientation.

Lorsqu'un utilisateur soumet un ticket, l'équipe de support doit comprendre le problème, déterminer sa nature, identifier le service compétent et estimer son niveau de priorité. Une classification manuelle peut prendre du temps et entraîner des erreurs d'orientation ou de priorisation.

TicketSense propose d'étudier des modèles de NLP capables de prédire ces informations à partir du texte du ticket.

### Problématique

**Dans quelle mesure des modèles de Machine Learning et de Deep Learning peuvent-ils exploiter le contenu textuel d'un ticket de support pour en prédire automatiquement le type, le département destinataire et le niveau de priorité ?**

## 2. Objectifs et tâches NLP retenues

Le projet comporte trois tâches de classification supervisée. Elles utilisent le contenu textuel du ticket comme entrée.

### Tâche 1 — Ticket Type Classification

Prédire la catégorie ou la nature du ticket à partir de sa description.

- **Entrée :** sujet et description du ticket (`subject` + `body`).
- **Sortie :** catégorie du ticket, parmi les valeurs réellement présentes dans la colonne `type`.
- **Objectif :** identifier la nature de la demande afin de faciliter sa compréhension et son traitement.

Les classes exactes seront relevées dans le CSV retenu. Elles ne seront pas supposées à l'avance.

### Tâche 2 — Department Routing

Prédire le département ou la file de support à laquelle le ticket doit être affecté.

- **Entrée :** sujet et description du ticket (`subject` + `body`).
- **Sortie :** département/file de support, à partir des valeurs de la colonne `queue`.
- **Objectif :** orienter automatiquement le ticket vers l'équipe la plus appropriée.

Le terme `queue` du dataset désigne une file ou un groupe de support. Il faudra vérifier la signification précise de chaque classe avant de la présenter comme un département métier.

### Tâche 3 — Priority Classification

Prédire le niveau de priorité du ticket à partir de son contenu.

- **Entrée :** sujet et description du ticket (`subject` + `body`).
- **Sortie :** niveau de priorité, à partir des valeurs de la colonne `priority`.
- **Objectif :** aider à identifier les tickets auxquels le système de support attribue une priorité plus élevée.

Les valeurs exactes des classes et leur distribution devront être vérifiées dans le fichier CSV avant de figer le périmètre.

### Périmètre retenu

| Tâche | Variable cible | Statut |
|---|---|---|
| Ticket Type Classification | `type` | Retenue |
| Department Routing | `queue` | Retenue |
| Priority Classification | `priority` | Retenue sous réserve de l'audit des labels |

**Sentiment Analysis n'est pas inclus dans le périmètre**, car le dataset retenu ne fournit pas de colonne de sentiment directement annotée. Ajouter cette tâche nécessiterait un autre jeu de données ou un travail d'annotation distinct.

## 3. Dataset envisagé

Le dataset envisagé est **Multilingual Customer Support Tickets**, publié par Tobias Bueck sur Kaggle.

- **Version ciblée :** version 5.2.
- **Fichier ciblé :** `aa_dataset-tickets-multi-lang-5-2-50-version.csv`.
- **Taille annoncée pour cette version :** 28 587 tickets.
- **Langues annoncées :** anglais et allemand.
- **Champs utiles :** `subject`, `body`, `type`, `queue`, `priority`, `language`, ainsi que des champs de réponse et de tags.
- **Source :** https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets

Pour limiter la variabilité linguistique, le projet pourra retenir uniquement les tickets en anglais, après vérification de la distribution et de la qualité des données.

### Sélection des variables

- **Entrées du modèle :** `subject` et `body`.
- **Cibles :** `type`, `queue` et `priority`.
- **À exclure des entrées :** `answer`, car il s'agit de la réponse du support et son utilisation pourrait introduire une fuite d'information. Les colonnes servant de cibles ne doivent évidemment pas être utilisées comme entrées.

### Limites connues à documenter

Le dataset est présenté dans des travaux secondaires comme un jeu de données généré/synthétique plutôt que comme un historique brut de tickets d'une entreprise réelle. Cela ne l'empêche pas d'être exploitable pour une expérimentation académique, mais limite la généralisation des résultats à un véritable service client.

Les labels `priority` doivent être interprétés comme les priorités présentes dans le dataset, et non comme une mesure universelle de l'urgence ou du respect d'un SLA réel.

La version exacte, la licence applicable et les conditions de réutilisation devront être vérifiées sur la source retenue avant la diffusion du dataset ou de ses extraits.

## 4. Approches envisagées

### Baseline Machine Learning

**TF-IDF + Logistic Regression**

Cette approche servira de référence pour mesurer les performances d'un modèle classique fondé sur les représentations TF-IDF des textes.

Elle sera entraînée séparément pour chacune des trois tâches de classification.

### Approche Deep Learning

**DistilBERT fine-tuné avec PyTorch**

Le modèle envisagé est DistilBERT, un Transformer pré-entraîné qui sera adapté aux tickets de support par fine-tuning.

Une piste à étudier est une architecture multi-tâches (*Multi-Task Learning*) :
- un encodeur DistilBERT partagé ;
- une tête de classification pour `type` ;
- une tête de classification pour `queue` ;
- une tête de classification pour `priority`.

Cette architecture reste une proposition à expérimenter et à comparer à des modèles entraînés séparément. Elle ne sera retenue que si les résultats et les contraintes du projet la justifient.

### Bibliothèques envisagées

- Python
- Pandas et NumPy
- Scikit-learn
- PyTorch
- Hugging Face Transformers
- Matplotlib / Seaborn pour les visualisations

## 5. Évaluation

Les modèles seront évalués sur les mêmes partitions de données afin de permettre une comparaison équitable.

Métriques envisagées pour chaque tâche :
- Accuracy ;
- Precision ;
- Recall ;
- Macro-F1 ;
- matrice de confusion.

Le **Macro-F1** sera particulièrement important si les classes sont déséquilibrées, car il accorde le même poids à chaque classe.

Les résultats devront être présentés tâche par tâche. Une bonne performance sur une tâche ne garantit pas une bonne performance sur les deux autres.

## 6. Points de vigilance méthodologiques

1. **Audit préalable des labels :** vérifier les valeurs exactes, les effectifs par classe, les valeurs manquantes et les incohérences éventuelles dans `type`, `queue` et `priority`.
2. **Doublons et quasi-doublons :** rechercher les tickets identiques ou très similaires. Un découpage aléatoire simple peut placer des tickets presque identiques dans l'entraînement et le test et gonfler artificiellement les scores.
3. **Séparation des données :** lorsque des groupes de doublons/quasi-doublons sont identifiés, les conserver dans une même partition. Éviter toute fuite entre entraînement, validation et test.
4. **Langue :** décider et justifier si l'expérimentation porte uniquement sur l'anglais ou sur plusieurs langues.
5. **Déséquilibre des classes :** mesurer la distribution avant de choisir les stratégies d'entraînement et les métriques.
6. **Données synthétiques :** présenter explicitement cette limite et ne pas prétendre que les performances obtenues garantissent un résultat identique sur des tickets réels.
7. **Priorité :** ne pas confondre la prédiction du label `priority` du dataset avec une évaluation métier réelle de l'urgence.

## 7. Démonstration envisagée

Une petite application de démonstration pourra permettre à un utilisateur de :
1. saisir ou coller le sujet et la description d'un ticket ;
2. lancer l'analyse ;
3. visualiser le type prédit ;
4. visualiser la file/département prédit ;
5. visualiser la priorité prédite.

**Technologie envisagée :** Streamlit.

L'application sera une démonstration des modèles et non un système de gestion de tickets complet.

---

# Répartition des tâches — Premier livrable

## Objectif du premier livrable

Préparer une proposition cohérente et défendable de TicketSense : vérifier que le dataset permet bien les trois tâches, préciser les approches ML/DL, présenter l'architecture envisagée et identifier les principaux risques.

Le premier livrable porte sur l'étude et la proposition du projet. Il ne consiste pas encore à entraîner les modèles ni à développer l'application finale.

## Membre 1 — Dataset et exploration préliminaire

### Responsabilités

- Récupérer la version 5.2 du dataset Tobias Bueck et identifier précisément le fichier CSV utilisé.
- Vérifier la source, la licence et les conditions de réutilisation.
- Présenter la taille du dataset, les langues et les colonnes disponibles.
- Vérifier la présence des colonnes `type`, `queue` et `priority`.
- Extraire les valeurs distinctes et les effectifs de chaque variable cible.
- Vérifier sommairement les valeurs manquantes, les doublons exacts et quelques exemples de tickets.
- Examiner si les trois tâches sont réalisables avec les annotations disponibles.
- Signaler les limites connues, notamment le caractère synthétique du dataset et les éventuels déséquilibres.

### Livrable attendu

Une fiche descriptive du dataset comprenant :
- la source et la version exacte ;
- la taille, les langues et le schéma des colonnes ;
- les valeurs et distributions des trois variables cibles ;
- quelques exemples anonymisés ou représentatifs de tickets et de labels ;
- les problèmes de qualité repérés ;
- une conclusion sur la faisabilité des trois tâches.

**Important :** ne pas inventer les classes ni leurs distributions. Elles doivent être extraites du CSV effectivement téléchargé.

## Membre 2 — Approches Machine Learning et Deep Learning

### Responsabilités

- Définir la baseline **TF-IDF + Logistic Regression** pour les trois tâches.
- Présenter l'approche **DistilBERT fine-tuné avec PyTorch**.
- Expliquer les entrées du modèle (`subject` + `body`) et les trois sorties attendues (`type`, `queue`, `priority`).
- Étudier la possibilité d'une architecture multi-tâches avec un encodeur partagé et trois têtes de classification.
- Comparer les avantages et les limites d'un entraînement séparé et d'un entraînement multi-tâches.
- Identifier les bibliothèques nécessaires : Scikit-learn, PyTorch et Hugging Face Transformers.
- Proposer les métriques : Accuracy, Precision, Recall, Macro-F1 et matrices de confusion.
- Expliquer pourquoi le Macro-F1 est utile en présence de classes déséquilibrées.

### Livrable attendu

- Une description claire de la baseline ML.
- Une description de l'approche Deep Learning.
- Un schéma simple du pipeline d'entraînement et de prédiction.
- Une présentation de l'architecture multi-tâches envisagée.
- Les métriques retenues et leur justification.

## Membre 3 — Application, architecture et organisation

### Responsabilités

- Définir les fonctionnalités principales de la démonstration TicketSense.
- Décrire le parcours utilisateur : saisie du ticket, analyse, affichage des trois prédictions.
- Proposer l'architecture générale : réception du texte, prétraitement, modèle, prédictions et interface.
- Proposer une interface de démonstration avec **Streamlit**.
- Identifier les risques techniques et proposer des pistes de mitigation :
  - doublons et quasi-doublons pouvant provoquer une fuite de données ;
  - déséquilibre des classes ;
  - données synthétiques et généralisation limitée ;
  - tickets longs ou textes incomplets ;
  - coût d'entraînement et ressources de calcul ;
  - erreurs de classification et confiance excessive dans les prédictions.
- Préparer un planning prévisionnel jusqu'à l'échéance finale.

### Livrable attendu

- Un schéma fonctionnel de l'application.
- Une architecture préliminaire.
- Une liste des risques et des solutions envisagées.
- Un planning prévisionnel.

---

## Travail collectif — Préparation de la proposition

Les membres se réunissent pour :

1. Mettre en commun les trois livrables.
2. Vérifier que le dataset permet bien les trois tâches retenues.
3. Valider les classes à partir des valeurs réellement présentes dans le CSV.
4. Harmoniser la problématique, les entrées, les sorties, les approches et les métriques.
5. Vérifier la cohérence entre le périmètre annoncé, le dataset et l'architecture proposée.
6. Finaliser la fiche de proposition et préparer les diapositives.

Chaque membre doit comprendre et pouvoir expliquer les choix présentés.

Membre	Partie à présenter
Membre 1	Problématique, dataset, caractéristiques et faisabilité des trois tâches
Membre 2	Approches NLP : baseline ML, DistilBERT, Multi-Task Learning et métriques
Membre 3	Application, architecture, démonstration envisagée, risques et planning

## Après validation du sujet

Les étapes suivantes appartiennent à la réalisation du projet final, et non au premier livrable :

- réaliser une EDA complète ;
- traiter les valeurs manquantes et les doublons selon une stratégie justifiée ;
- identifier les quasi-doublons et construire des partitions sans fuite de données ;
- préparer les données et documenter le prétraitement ;
- entraîner les baselines ML ;
- fine-tuner DistilBERT avec PyTorch ;
- comparer l'approche multi-tâches aux modèles séparés si le temps et les ressources le permettent ;
- effectuer des améliorations justifiées ;
- comparer les modèles sur le même jeu de test ;
- présenter les courbes d'apprentissage ;
- analyser les erreurs, les biais et les limites ;
- développer et tester la démonstration Streamlit avec les modèles entraînés ;
- préparer le dépôt Git, le README technique, les dépendances et les instructions de reproduction.

## Règles de travail

- Ne pas entraîner de modèle avant d'avoir validé la qualité des données et le protocole de séparation.
- Ne pas utiliser `answer` comme entrée du modèle.
- Ne pas présenter les labels de priorité comme une vérité métier universelle.
- Ne pas annoncer des résultats expérimentaux avant d'avoir effectué les expériences.
- Documenter les décisions et les limites plutôt que de les masquer.
