# Fiche de proposition de sujet "COMPASS" 

## 1. Intitulé du projet

**COMPASS** - Intelligent Support Ticket Classification and Routing

## 2. Problématique

Lorsqu'un utilisateur soumet un ticket de support, l'équipe doit comprendre le problème, déterminer sa nature, identifier le service compétent et estimer son niveau de priorité. Réalisée à la main, cette classification prend du temps et peut conduire à des erreurs d'orientation ou de priorisation.

**Question de recherche :** dans quelle mesure des modèles de Machine Learning et de Deep Learning peuvent-ils exploiter le contenu textuel d'un ticket de support pour en prédire automatiquement le type, le département destinataire et le niveau de priorité ?

**Intérêt du sujet :**

- un problème concret et courant (support client et support informatique) ;
- trois tâches de classification à partir du même texte, de difficultés différentes (4, 10 et 3 classes) ;
- une comparaison chiffrée entre une approche classique (TF-IDF + régression logistique) et un modèle de Deep Learning (DistilBERT affiné avec PyTorch).

## 3. Tâche de NLP visée

**Classification supervisée de textes** (multi-classes, une seule étiquette par ticket). Les trois tâches utilisent la même entrée : le sujet et la description du ticket (`subject` + `body`).

| Tâche | Cible | Classes (extraites du CSV) | Objectif |
|---|---|---|---|
| Classification du type de ticket | `type` | Incident, Request, Problem, Change | Identifier la nature de la demande pour faciliter son traitement |
| Routage vers une file de support | `queue` | 10 files : Technical Support, Product Support, Customer Service, IT Support, Billing and Payments, Returns and Exchanges, Service Outages and Maintenance, Sales and Pre-Sales, Human Resources, General Inquiry | Orienter automatiquement le ticket vers l'équipe la plus appropriée |
| Classification de la priorité | `priority` | low, medium, high | Repérer les tickets auxquels le dataset attribue une priorité plus élevée |

- `queue` désigne une file ou un groupe de support du dataset, assimilée ici à un département.
- Hors périmètre : l'analyse de sentiment, car le dataset ne fournit pas de colonne de sentiment annotée.

## 4. Jeu de données

### 4.1 Source, licence et accessibilité

| | |
|---|---|
| Jeu de données | Customer IT Support – Ticket Dataset (« Multilingual Customer Support Tickets ») |
| Auteur | Tobias Bueck |
| Plateforme | Kaggle |
| URL | https://www.kaggle.com/datasets/tobiasbueck/multilingual-customer-support-tickets |
| Fichier utilisé | `aa_dataset-tickets-multi-lang-5-2-50-version.csv` |
| Licence | **CC BY 4.0** (Attribution 4.0 International) : réutilisation et adaptation autorisées à condition de citer l'auteur et la source. |
| Accessibilité | Téléchargement gratuit depuis Kaggle (compte requis). |
| Téléchargé le | 14 décembre 2026 |

### 4.2 Caractéristiques générales

| | |
|---|---|
| Taille | 28 587 tickets (lignes), 16 colonnes |
| Langues | anglais : 16 338 (57,2 %) ; allemand : 12 249 (42,8 %) |
| Entrées du modèle | `subject` (sujet) et `body` (corps du ticket) |
| Cibles | `type`, `queue`, `priority` |
| Colonnes non utilisées en entrée | `answer` (réponse de l'agent : risque de fuite d'information) ; `tag_1` à `tag_8` (mots-clés attribués au ticket, indisponibles au moment de l'usage et possiblement liés aux labels) ; `language`, `version` |

**Colonne `version` :** le fichier contient trois valeurs, alors que son nom évoque la version 5.2 :

| Version | Tickets | en | de | `subject` vide | Longueur moy. (mots) |
|---:|---:|---:|---:|---:|---:|
| 51 | 869 | 551 | 318 | 0,0 % | 84,2 |
| 52 | 9 119 | 5 346 | 3 773 | 16,5 % | 62,6 |
| 400 | 18 599 | 10 441 | 8 158 | 12,5 % | 54,8 |

Les trois versions contiennent des tickets du même type, avec des proportions de classes très proches (écarts de quelques points seulement) : les labels sont donc cohérents d'une version à l'autre. Les versions diffèrent surtout par leur style : la version 51 a des textes plus longs et aucun sujet vide, alors que les versions 52 et 400 ont des textes plus courts et des sujets parfois vides. La version 51 ne compte que 869 tickets, ses pourcentages sont donc moins fiables. Nous conservons les trois versions et nous analyserons les résultats par version lors de l'analyse d'erreurs.

### 4.3 Variables cibles

Les classes ci-dessous sont extraites du fichier CSV, elles n'ont pas été supposées.

**`type` (4 classes)**

| Classe | Effectif | % |
|---|---:|---:|
| Incident | 11 466 | 40,1 |
| Request | 8 187 | 28,6 |
| Problem | 6 012 | 21,0 |
| Change | 2 922 | 10,2 |

**`priority` (3 classes)**

| Classe | Effectif | % |
|---|---:|---:|
| medium | 11 515 | 40,3 |
| high | 11 178 | 39,1 |
| low | 5 894 | 20,6 |

**`queue` (10 classes)**

| Classe | Effectif | % |
|---|---:|---:|
| Technical Support | 8 362 | 29,3 |
| Product Support | 5 252 | 18,4 |
| Customer Service | 4 268 | 14,9 |
| IT Support | 3 433 | 12,0 |
| Billing and Payments | 2 788 | 9,8 |
| Returns and Exchanges | 1 437 | 5,0 |
| Service Outages and Maintenance | 1 148 | 4,0 |
| Sales and Pre-Sales | 918 | 3,2 |
| Human Resources | 576 | 2,0 |
| General Inquiry | 405 | 1,4 |

- `queue` désigne la file de support du dataset (définie par l'auteur sur Kaggle), assimilée ici à un département. Le chevauchement entre files proches sera examiné lors de l'analyse d'erreurs.
- Pour `priority`, la description Kaggle parle de niveau « Critical », mais le CSV contient les valeurs `low`, `medium` et `high`. Ce sont ces valeurs qui sont utilisées.
- `queue` est fortement déséquilibrée (rapport de 20,6 entre Technical Support et General Inquiry) : le Macro-F1 est donc justifié. `type` et `priority` sont moins déséquilibrées, mais `Change` (10,2 %) et `low` (20,6 %) restent minoritaires.

### 4.4 Qualité des données

- **Valeurs manquantes :** aucune dans les trois cibles ni dans `body`. `subject` est vide pour 3 838 tickets (13,4 %) ; l'entrée du modèle étant `subject` + `body`, ces tickets restent exploitables.
- **Doublons :** 0 doublon exact (sur toutes les colonnes, sur `subject` + `body` et sur `body`) ; 2 quasi-doublons après normalisation du texte (minuscules, sans chiffres ni ponctuation) ; aucun groupe de textes identiques avec des labels différents.
- **Longueur des tickets (mots, `subject` + `body`) :** moyenne 58,2 ; médiane 59 ; 95ᵉ percentile 97 ; maximum 180 ; 0,3 % des tickets dépassent 128 mots. La longueur maximale en tokens sera fixée avec le tokenizer.
- **Biais de langue :** les distributions de `type`, `queue` et `priority` sont quasi identiques en anglais et en allemand.
- **Cohérence avec la description Kaggle :** celle-ci cite cinq langues (EN, DE, ES, FR, PT) dans son tableau, mais le fichier n'en contient que deux (en, de).

### 4.5 Faisabilité des trois tâches

Les trois cibles sont présentes, complètes, avec respectivement 4, 10 et 3 classes. Un test **indicatif** a été réalisé sur les tickets en anglais (TF-IDF + régression logistique avec pondération des classes, découpage 80/20 groupé par texte normalisé, graine 42, un seul découpage). Ce n'est pas la baseline finale.

| Tâche | Accuracy | Macro-F1 | Lecture |
|---|---:|---:|---|
| `type` | 0,859 | 0,873 | signal fort |
| `queue` | 0,534 | 0,549 | réalisable, difficile |
| `priority` | 0,619 | 0,611 | réalisable, signal moyen |

Observations sur les liens entre cibles :

- `priority` dépend nettement de `queue` : Service Outages and Maintenance est à 71,0 % `high`, Technical Support à 58,6 % `high`, General Inquiry à 55,6 % `low`.
- `priority` dépend peu de `type` : la part de `high` varie de 33,3 % (Request) à 43,0 % (Incident).
- Les labels sont liés entre eux ; un modèle unique qui prédit les trois à la fois (multi-tâches) pourrait en profiter. Cette piste sera comparée à trois modèles séparés.

**Conclusion :** les trois tâches sont réalisables ; `type` est la plus facile, `queue` la plus difficile, `priority` est retenue avec réserve (signal moyen).

### 4.6 Limites et précautions

- Les labels de `queue` semblent partiellement bruités (des demandes proches peuvent recevoir des files différentes) ; observé sur quelques exemples, à confirmer par l'analyse d'erreurs.
- L'absence de données personnelles sera vérifiée lors de l'analyse exploratoire complète ; les quasi-doublons seront traités par une vérification de similarité avant le découpage entraînement / validation / test.

### 4.7 Périmètre linguistique

Les labels étant distribués de la même façon en anglais et en allemand, la langue relève d'un choix de périmètre. Le projet porte principalement sur l'anglais (16 338 tickets). Une extension multilingue (anglais et allemand) sera évaluée ensuite comme démarche d'amélioration, avec des résultats rapportés par langue.

## 5. Approche envisagée

**Principe général.** Les trois tâches (`type`, `queue`, `priority`) reçoivent la même entrée, le sujet et la description du ticket concaténés (`subject` + `body`), et sont évaluées sur les mêmes partitions. Deux familles de modèles sont comparées : une baseline de Machine Learning classique et un modèle de Deep Learning fondé sur un Transformer pré-entraîné. Aucun résultat final n'est annoncé à ce stade : les expériences seront menées après validation du sujet.

### 5.1 Préparation des données

- **Périmètre :** tickets en anglais (16 338), conformément au périmètre linguistique retenu ; l'extension anglais + allemand viendra ensuite comme amélioration.
- **Entrée :** `subject` et `body` concaténés avec un séparateur. Les tickets dont le sujet est vide (13,4 % du fichier) restent exploitables. Les colonnes `answer`, `tag_1` à `tag_8` et les cibles ne sont jamais utilisées comme entrées.
- **Partitions :** découpage entraînement / validation / test (proportions à fixer), les groupes de quasi-doublons étant conservés dans une seule partition. Les mêmes partitions sont utilisées pour tous les modèles ; le jeu de test n'est jamais utilisé pour le réglage.

### 5.2 Baseline Machine Learning : TF-IDF + régression logistique

Le texte est transformé en vecteurs TF-IDF : chaque mot ou groupe de mots est pondéré par sa fréquence dans le ticket et par sa rareté dans l'ensemble des tickets. Une régression logistique multi-classe est ensuite entraînée sur ces vecteurs.

- un modèle indépendant par tâche (trois modèles au total) ;
- unigrammes et bigrammes, mise en minuscules, vocabulaire limité aux termes suffisamment fréquents ;
- pondération des classes (`class_weight`) pour tenir compte du déséquilibre, notamment sur `queue` ;
- réglage de la régularisation (`C`), des n-grammes et de la taille du vocabulaire sur le jeu de validation uniquement.

**Justification.** Cette baseline est rapide à entraîner sur CPU, reproductible et interprétable (coefficients par mot). Elle fixe le niveau minimal que le modèle de Deep Learning doit dépasser pour être justifié. Le test indicatif de la section 4 n'est pas cette baseline finale.

### 5.3 Modèle de Deep Learning : DistilBERT affiné avec PyTorch

DistilBERT est une version allégée de BERT obtenue par distillation. Pré-entraîné sur de grands corpus, il produit une représentation contextuelle du texte ; une tête de classification (couche linéaire avec dropout) est ajoutée au-dessus de la représentation du jeton `[CLS]`, puis l'ensemble est affiné sur les tickets.

- **Modèle :** `distilbert-base-uncased` pour l'anglais. Pour l'extension multilingue : la variante `distilbert-base-multilingual-cased`.
- **Tokenisation :** tokenizer de DistilBERT (Hugging Face Transformers), avec troncature. Les tickets mesurent en moyenne 58 mots et 0,3 % dépassent 128 mots ; la longueur maximale en tokens sera fixée après mesure avec le tokenizer.
- **Entraînement :** optimiseur AdamW, petit taux d'apprentissage (de l'ordre de $2\times10^{-5}$ à $5\times10^{-5}$, à confirmer sur la validation), période de montée en charge (*warmup*), peu d'epochs, entropie croisée pondérée par les classes, graines aléatoires fixées.
- **Arrêt anticipé :** sur le Macro-F1 de validation, avec sauvegarde du meilleur point de reprise.
- **Ressources :** GPU gratuit de Google Colab ou de Kaggle (voir les risques).

### 5.4 Architecture multi-tâches

Les trois cibles étant liées (par exemple, `priority` dépend nettement de `queue`, voir la section 4), nous étudions une architecture multi-tâches : un seul encodeur DistilBERT partagé et trois têtes de classification indépendantes, une par cible. La perte totale est la somme pondérée des trois entropies croisées :

$$\mathcal{L} = w_1\,\mathcal{L}_{\mathrm{type}} + w_2\,\mathcal{L}_{\mathrm{queue}} + w_3\,\mathcal{L}_{\mathrm{priority}}$$

Les poids $w_i$ sont égaux au départ, puis éventuellement ajustés sur la validation.

```
            subject + body
                  |
         Encodeur DistilBERT partagé
            /        |        \
       tête type  tête queue  tête priority
       (4 classes) (10 classes) (3 classes)
```

**Séparé ou multi-tâches.** L'entraînement séparé (trois encodeurs) isole chaque tâche, sans interférence, mais coûte trois fois plus cher à entraîner et à charger. Le modèle multi-tâches réduit ce coût (un seul modèle pour l'application) et peut profiter du lien entre les cibles, mais une tâche peut en dégrader une autre et l'équilibrage des pertes doit être réglé. Cette architecture reste une hypothèse : elle ne sera retenue que si elle égale ou dépasse les modèles séparés, ou si son gain en coût justifie un écart de performance mesuré.

### 5.5 Pistes d'amélioration

Après les premiers résultats, des améliorations seront testées une par une et justifiées par la validation : pondération des classes ou des pertes, réglage des hyperparamètres (taux d'apprentissage, longueur maximale, nombre d'epochs), extension multilingue anglais + allemand avec résultats rapportés par langue, et comparaison des poids $w_i$ de la perte multi-tâches.

### 5.6 Pipeline et outils

**Entraînement :** Données (anglais) → Découpage groupé train / val / test → Entraînement ML et DL → Évaluation sur le jeu de test

**Prédiction :** Texte saisi (`subject` + `body`) → Même prétraitement qu'à l'entraînement → Modèle retenu → `type`, `queue`, `priority` + confiance

**Bibliothèques :** Pandas et NumPy (données), Scikit-learn (TF-IDF, régression logistique, découpage, métriques), PyTorch et Hugging Face Transformers (DistilBERT), Matplotlib et Seaborn (courbes et matrices de confusion).

## 6. Évaluation

**Protocole.** Tous les modèles (baseline, DistilBERT séparé, multi-tâches) sont évalués sur les mêmes partitions, avec des partitions sans fuite entre entraînement, validation et test. Le jeu de test sert une seule fois, pour la comparaison finale. Les résultats sont présentés tâche par tâche, car une bonne performance sur une tâche ne garantit pas la même sur les deux autres. Si le temps le permet, plusieurs graines aléatoires seront utilisées pour estimer la variabilité, un seul découpage ne donnant qu'une estimation.

### 6.1 Métriques retenues

| Métrique | Rôle |
|---|---|
| Accuracy | part de tickets correctement classés ; simple, mais trompeuse si les classes sont déséquilibrées |
| Precision (macro) | parmi les tickets prédits dans une classe, part réellement de cette classe, moyennée sur les classes |
| Recall (macro) | parmi les tickets réellement d'une classe, part retrouvée, moyennée sur les classes |
| Macro-F1 | moyenne des F1 de chaque classe, $F1_c = \frac{2\,P_c\,R_c}{P_c + R_c}$ ; chaque classe pèse autant, quelle que soit sa taille |
| Matrice de confusion | montre quelles classes sont confondues entre elles (par exemple, des files de support proches) |

### 6.2 Justification du Macro-F1

Le Macro-F1 est la métrique principale de comparaison, car les classes sont déséquilibrées : `queue` est fortement déséquilibrée (de 29,3 % pour Technical Support à 1,4 % pour General Inquiry), et `Change` (10,2 %) et `low` (20,6 %) restent minoritaires. Un modèle qui ignore les petites classes mais prédit bien la classe majoritaire peut afficher une accuracy élevée avec un Macro-F1 faible ; le Macro-F1 pénalise ce comportement. L'accuracy est rapportée en complément.

### 6.3 Comparaison et analyse des résultats

- **Comparaison :** baseline TF-IDF + régression logistique, DistilBERT séparé et DistilBERT multi-tâches, sur le même jeu de test et pour les trois tâches.
- **Courbes d'apprentissage :** perte d'entraînement et de validation, et Macro-F1 de validation, par epoch, pour détecter le sous-apprentissage ou le surapprentissage.
- **Analyse d'erreurs :** matrices de confusion, exemples mal classés, résultats par version du fichier (51, 52, 400) et, avec l'extension multilingue, par langue.

### 6.4 Précautions d'interprétation

Le dataset étant synthétique, les scores ne garantissent pas les mêmes résultats sur de vrais tickets. Le label `priority` est celui du dataset, pas une mesure réelle de l'urgence. Aucun résultat n'est annoncé avant la réalisation des expériences.

## 7. Mode de déploiement envisagé

**Type d'interface.** Application web développée avec Streamlit (Python). L'utilisateur saisit le sujet et la description d'un ticket, lance l'analyse, puis obtient le type, la file (`queue`) et la priorité prédits, accompagnés d'un score de confiance. Il s'agit d'une démonstration des modèles, et non d'un système de gestion de tickets.

**Conteneurisation.** L'application sera conteneurisée avec Docker : une image regroupe le code, les dépendances et les poids du modèle entraîné. Cela garantit un environnement identique sur toutes les machines et permet un lancement en une seule commande.

**Journalisation et tests.**

- journalisation des requêtes : chaque analyse est enregistrée dans un fichier de logs (date, longueur du texte, prédictions, scores de confiance, erreurs d'entrée), sans conserver de données personnelles sensibles ;
- jeu de tests automatisés (`pytest`) : entrées valides, texte vide, texte trop long, caractères inattendus, vérification du format des trois prédictions et des scores de confiance.

**Hébergement prévu.**

- exécution locale avec Docker ;
- envisagé : Hugging Face Spaces (gratuit), qui accepte les applications Docker, pour un accès public par lien.

## 9. Risques identifiés

Les principales difficultés anticipées, et les mesures prévues pour les limiter, sont les suivantes.

- **Volume de données** : le dataset compte environ 28 587 tickets en anglais et en allemand. Après un éventuel filtrage sur l'anglais, certaines classes risquent d'avoir très peu d'exemples. *Mitigation :* compter les effectifs par classe après filtrage, puis regrouper ou écarter les classes trop petites, en le justifiant.
- **Ressources de calcul** : le fine-tuning de DistilBERT demande un GPU et du temps d'entraînement. *Mitigation :* utiliser le GPU gratuit de Google Colab ou de Kaggle, limiter la longueur maximale des textes, faire peu d'epochs et sauvegarder des checkpoints.
- **Déséquilibre des classes** : si certaines classes sont rares, l'accuracy devient trompeuse. *Mitigation :* mesurer les distributions avant l'entraînement, retenir le Macro-F1 comme métrique principale et pondérer les classes.
- **Doublons et quasi-doublons** : des tickets presque identiques répartis entre entraînement et test provoquent une fuite de données et gonflent artificiellement les scores. *Mitigation :* détecter les groupes de quasi-doublons et les conserver dans une seule partition (entraînement, validation ou test).
- **Données synthétiques** : le dataset est présenté comme généré, ce qui limite la généralisation à de vrais tickets. *Mitigation :* le documenter explicitement et ne pas affirmer que les performances seraient identiques en situation réelle.
- **Interprétation de la priorité** : le label `priority` est celui du dataset, non une mesure réelle de l'urgence ou d'un SLA. *Mitigation :* le préciser dans le rapport et dans l'application.
- **Fuite d'information** : utiliser la colonne `answer` ou une cible comme entrée fausserait les résultats. *Mitigation :* limiter les entrées à `subject` et `body`, avec vérification dans le code.
- **Tickets longs, vides ou incomplets** : ils peuvent dégrader la prédiction ou faire échouer l'application. *Mitigation :* troncature à une longueur maximale et contrôles d'entrée dans l'interface.
- **Confiance excessive dans les prédictions** : un utilisateur pourrait se fier aveuglément au modèle. *Mitigation :* afficher un score de confiance et présenter l'outil comme une aide à la décision.
