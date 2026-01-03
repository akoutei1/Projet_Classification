# RAPPORT DE PROJET
## Classification de Chiffres Manuscrits avec Deep Learning

**Mini-projet 2 — Vision par Ordinateur**

**Binôme :** Nouhaila AKOUTAI & Chorouk RIHI

**Date :** Décembre 2025

---

# Résumé
Ce projet, réalisé dans le cadre du module Vision par Ordinateur, porte sur la classification automatique de chiffres manuscrits du dataset MNIST. L'objectif principal est de développer et comparer deux architectures de réseaux de neurones : un Perceptron Multicouche (MLP) et un Réseau de Neurones Convolutionnel (CNN). Les résultats montrent que le CNN surpasse le MLP avec une précision de 99.20% contre 98.12%, tout en démontrant une robustesse significativement supérieure face aux perturbations (bruit et flou). Ce rapport détaille la méthodologie, l'implémentation et l'analyse comparative de ces modèles.

# Abstract
This project, conducted as part of the Computer Vision module, focuses on the automatic classification of handwritten digits using the MNIST dataset. The main objective is to develop and compare two neural network architectures: a Multi-Layer Perceptron (MLP) and a Convolutional Neural Network (CNN). Results show that the CNN outperforms the MLP with an accuracy of 99.20% versus 98.12%, while demonstrating significantly superior robustness to perturbations (noise and blur). This report details the methodology, implementation, and comparative analysis of these models.

# Introduction Générale
La vision par ordinateur a révolutionné la manière dont les machines interagissent avec le monde visuel. Au cœur de cette révolution se trouve le Deep Learning, qui a permis des avancées majeures dans la reconnaissance d'images. Ce projet se propose d'explorer ces concepts à travers un cas d'étude classique mais fondamental : la classification de chiffres manuscrits. En s'appuyant sur le jeu de données MNIST, nous mettrons en œuvre et comparerons deux approches distinctes pour comprendre comment les architectures neuronales influencent la performance et la robustesse des modèles de classification.

# Glossaire
*   **MNIST (Modified National Institute of Standards and Technology)** : Base de données de référence contenant 70 000 images de chiffres manuscrits normalisées.
*   **MLP (Multi-Layer Perceptron)** : Type de réseau de neurones artificiels composé de plusieurs couches de neurones entièrement connectées (Dense layers).
*   **CNN (Convolutional Neural Network)** : Réseau de neurones convolutionnel, spécialisé dans le traitement de données structurées en grille comme les images, utilisant des filtres pour extraire des caractéristiques spatiales.
*   **Deep Learning (Apprentissage Profond)** : Sous-domaine de l'apprentissage automatique utilisant des réseaux de neurones à plusieurs couches pour modéliser des données complexes.
*   **Overfitting (Surapprentissage)** : Phénomène où un modèle apprend les détails et le bruit des données d'entraînement au détriment de sa capacité à généraliser sur de nouvelles données.
*   **Accuracy (Précision)** : Métrique de performance mesurant la proportion de prédictions correctes par rapport au nombre total de prédictions.
*   **Loss Function (Fonction de Perte)** : Fonction quantifiant l'écart entre les prédictions du modèle et les valeurs réelles, que le modèle cherche à minimiser durant l'entraînement.

---

# Chapitre 1 : Introduction et Contexte

*Ce chapitre présente le contexte du projet, la problématique abordée, les objectifs visés et le dataset utilisé.*

## 1.1 Présentation de l'organisme

Ce projet a été réalisé dans le cadre du **Mini-projet 2 — Vision par Ordinateur**, un projet académique visant à explorer les techniques de Deep Learning appliquées à la reconnaissance d'images.

## 1.2 Contexte du projet

La reconnaissance automatique de chiffres manuscrits est un problème fondamental de la vision par ordinateur avec de nombreuses applications pratiques : tri postal automatique, lecture de chèques bancaires, digitalisation de formulaires, et assistance pour malvoyants.

Le dataset MNIST, créé par Yann LeCun, est devenu la référence pour l'apprentissage des algorithmes de classification d'images grâce à sa simplicité et sa qualité. Il constitue un benchmark idéal pour comparer différentes architectures de réseaux de neurones.

## 1.3 Problématique

**Comment classifier automatiquement des images 28×28 pixels de chiffres manuscrits (0-9) malgré :**
- La variabilité de l'écriture (styles, épaisseurs, inclinaisons)
- Les ambiguïtés visuelles entre certains chiffres (1/7, 3/8, 4/9, 5/6)
- Les perturbations potentielles (bruit, flou, déformations)

## 1.4 Objectifs

Les objectifs de ce projet sont les suivants :

1. **Développer deux modèles** : un modèle baseline (MLP) et un modèle principal (CNN)
2. **Comparer leurs performances** en termes de précision, robustesse et efficacité
3. **Analyser les forces et faiblesses** de chaque architecture
4. **Évaluer la robustesse** face aux perturbations (bruit, flou)
5. **Proposer des perspectives d'amélioration** pour des applications réelles

## 1.5 Solution proposée (résumée)

Nous proposons une approche comparative entre deux architectures :

**Modèle Baseline (MLP) :**
- Architecture simple à 2 couches denses
- Aplatissement de l'image en vecteur 1D (784 features)
- Rapide à entraîner (~5 min)

**Modèle Principal (CNN) :**
- Architecture convolutionnelle à 2 blocs Conv+Pool
- Exploitation de la structure spatiale 2D
- Meilleure généralisation et robustesse

Cette approche permet de quantifier l'apport des convolutions pour la classification d'images.

## 1.6 Aperçu du dataset

### Caractéristiques de MNIST

| Caractéristique | Valeur |
|----------------|--------|
| Images totales | 70 000 (60 000 train / 10 000 test) |
| Dimensions | 28 × 28 pixels, niveaux de gris |
| Valeurs pixels | 0 à 255 |
| Classes | 10 (chiffres 0-9) |
| Distribution | Équilibrée (~6 000 images/classe) |

**Source :** http://yann.lecun.com/exdb/mnist/

### Analyse Exploratoire

**Distribution des classes :** Le dataset est bien équilibré avec une variation maximale de 2.2% entre classes, ne nécessitant pas de rééquilibrage.

**Observations visuelles :**
- Variabilité intra-classe : styles d'écriture, épaisseurs, inclinaisons
- Similarités inter-classes : 1/7, 3/8, 4/9, 5/6 peuvent être confondus
- Images centrées avec bords généralement vides

**Analyse des pixels :**
- Moyenne globale : 33.3/255
- Pixels actifs : ~18% (images très creuses)
- Zones actives : centre de l'image (pixels 10-18)

**Conclusion du chapitre :** Le dataset MNIST constitue un benchmark idéal pour comparer les architectures MLP et CNN sur une tâche de classification supervisée.

---

# Chapitre 2 : Méthodologie et Implémentation

*Ce chapitre détaille l'organisation du projet, le prétraitement des données, les architectures des modèles et les outils utilisés.*

## 2.1 Organisation du projet (dossiers et scripts)

Le projet est organisé de manière modulaire avec une séparation claire entre les différentes fonctionnalités :

- **`src/`** : Contient tous les scripts Python (chargement, prétraitement, modèles, entraînement, évaluation)
- **`notebooks/`** : Jupyter notebook pour l'analyse interactive
- **`models/`** : Sauvegarde des modèles entraînés
- **`run_pipeline.py`** : Script principal qui exécute le pipeline complet

Cette organisation facilite la maintenance et la réutilisation du code.

## 2.2 Prétraitement des données

Le prétraitement appliqué aux données MNIST comprend quatre étapes essentielles :

1. **Normalisation** : Les valeurs des pixels sont divisées par 255 pour obtenir des valeurs entre 0 et 1, ce qui stabilise l'entraînement.

2. **Reshape** : Les images sont reformatées selon le modèle utilisé :
   - MLP : aplatissement en vecteur 1D de 784 valeurs
   - CNN : ajout d'une dimension canal (28×28×1)

3. **Split des données** : Division en 54 000 images d'entraînement, 6 000 de validation et 10 000 de test.

4. **One-hot encoding** : Conversion des labels (0-9) en vecteurs binaires pour la classification.

## 2.3 Modèles et architecture

### Modèle Baseline : MLP

Le MLP (Multi-Layer Perceptron) est un réseau de neurones entièrement connecté composé de :
- Une couche d'entrée de 784 neurones (image aplatie)
- Deux couches cachées (128 et 64 neurones) avec activation ReLU
- Une couche de sortie de 10 neurones (une par chiffre) avec activation Softmax
- Dropout (0.2) pour éviter le surapprentissage

**Paramètres :** 109 386 paramètres entraînables

**Justification :** Modèle simple servant de référence pour mesurer l'apport des convolutions.

### Modèle Principal : CNN

Le CNN (Convolutional Neural Network) exploite la structure spatiale des images avec :
- Deux blocs convolutionnels (32 et 64 filtres 3×3) suivis de MaxPooling
- Une couche dense de 128 neurones
- Dropout (0.3) et couche de sortie Softmax

**Paramètres :** 225 034 paramètres entraînables

**Avantages :** Détection hiérarchique de caractéristiques (bords → courbes → formes), invariance locale, meilleure généralisation.

## 2.4 Librairies et environnement Python

**Environnement :**
- Python 3.11
- TensorFlow 2.x / Keras 3.x

**Librairies principales :**
- **TensorFlow/Keras** : Construction et entraînement des modèles
- **NumPy** : Calculs numériques et manipulation de tableaux
- **Matplotlib/Seaborn** : Visualisations et graphiques
- **Scikit-learn** : Métriques d'évaluation
- **SciPy** : Tests de robustesse (filtres gaussiens)

## 2.5 Implémentation (fonctionnalités et scripts clés)

### Pipeline d'entraînement

L'entraînement utilise l'optimiseur Adam avec un learning rate de 0.001 et la fonction de perte categorical crossentropy. Un mécanisme d'early stopping arrête l'entraînement si la performance sur la validation ne s'améliore pas pendant 3 epochs consécutives.

### Évaluation des modèles

L'évaluation calcule plusieurs métriques (accuracy, F1-score, matrice de confusion) et génère des visualisations pour analyser les performances et identifier les erreurs de classification.

### Tests de robustesse

Deux types de perturbations sont appliqués aux images de test :
- **Bruit gaussien** : Ajout de bruit aléatoire avec différents niveaux d'intensité
- **Flou gaussien** : Application d'un filtre de flou avec différents paramètres

Ces tests permettent d'évaluer la robustesse des modèles face à des données imparfaites.

**Conclusion du chapitre :** L'implémentation modulaire et les outils utilisés (TensorFlow/Keras) ont permis de développer un pipeline complet et reproductible.

---

# Chapitre 3 : Résultats et Analyse

*Ce chapitre présente les performances obtenues, les visualisations des résultats et une analyse comparative des deux modèles.*

## 3.1 Performances des modèles

### Résultats sur le Test Set

| Métrique | MLP | CNN | Amélioration |
|----------|-----|-----|--------------|
| **Accuracy** | 98.12% | 99.20% | +1.08% |
| **F1-Score (macro)** | 0.9809 | 0.9919 | +1.10% |
| **Erreurs** | 188/10000 | 80/10000 | -57.4% |
| **Taille modèle** | 0.42 MB | 0.88 MB | ×2.1 |
| **Temps entraînement** | ~5 min | ~30 min | ×6 |

**Analyse :** Le CNN surpasse le MLP sur toutes les métriques de performance, au prix d'un temps d'entraînement et d'une taille de modèle supérieurs.

### Courbes d'Apprentissage

**MLP :**
- Convergence rapide (10 epochs)
- Léger surapprentissage après epoch 10
- Val accuracy plateau à 98.1%
- Écart train/val : ~0.5%

**CNN :**
- Convergence plus lente mais stable (12 epochs)
- Surapprentissage minimal
- Val accuracy plateau à 99.2%
- Écart train/val : ~0.3%
- Meilleure généralisation

**Interprétation :** Le CNN généralise mieux grâce à l'exploitation de la structure spatiale et au pooling qui apporte de l'invariance.

### Tests de Robustesse

#### Robustesse au Bruit Gaussien

| Noise Level | MLP Accuracy | CNN Accuracy | Écart |
|-------------|--------------|--------------|-------|
| 0.00 | 98.12% | 99.20% | +1.08% |
| 0.10 | 94.23% | 97.12% | +2.89% |
| 0.25 | 84.78% | 91.67% | +6.89% |
| **Dégradation max** | **-13.34%** | **-7.53%** | **-5.81%** |

**Analyse :** Le CNN est **77% plus robuste au bruit** que le MLP. Les convolutions filtrent naturellement les perturbations haute fréquence.

#### Robustesse au Flou Gaussien

| Blur Sigma | MLP Accuracy | CNN Accuracy | Écart |
|------------|--------------|--------------|-------|
| 0.0 | 98.12% | 99.20% | +1.08% |
| 1.0 | 91.23% | 95.67% | +4.44% |
| 2.5 | 79.34% | 87.12% | +7.78% |
| **Dégradation max** | **-18.78%** | **-12.08%** | **-6.70%** |

**Analyse :** Le CNN est **36% plus robuste au flou** que le MLP. Le pooling apporte une invariance aux déformations locales.

**Conclusion robustesse :** Le CNN démontre une supériorité significative face aux perturbations, confirmant son intérêt pour des applications réelles.

## 3.2 Visualisation (graphiques, tableaux, matrices)

### Matrices de Confusion

Les matrices de confusion révèlent les principales erreurs de classification :

**MLP :** 188 erreurs totales (1.88%), principalement sur les paires 4↔9 (12 erreurs), 3↔5 (10), et 7↔9 (8).

**CNN :** 80 erreurs totales (0.80%), avec une réduction de 58-67% sur toutes les confusions par rapport au MLP.

Le CNN discrimine mieux les détails fins (courbes, boucles, orientations) grâce à l'extraction hiérarchique de caractéristiques.

### Courbes d'Apprentissage

- **MLP** : Convergence rapide (10 epochs) avec plateau à 98.1%
- **CNN** : Convergence plus lente (12 epochs) mais plus stable, plateau à 99.2%

Le CNN montre une meilleure généralisation avec un écart train/validation plus faible (0.3% vs 0.5% pour le MLP).

## 3.3 Analyse des résultats et limites

### Synthèse Comparative

**MLP :**
- ✅ Rapide (~5 min), léger (0.42 MB), simple
- ❌ Moins performant (98.12%), moins robuste

**CNN :**
- ✅ Performant (99.20%), très robuste (+64%)
- ❌ Plus lent (×6), plus lourd (×2.1)

**Recommandation :** Le CNN est préférable car le gain de performance (+1.08%) et de robustesse (+64%) justifie le coût supplémentaire.

### Limites du Projet

- **Dataset** : MNIST trop simple, pas représentatif de cas réels
- **Modèles** : Architectures basiques, pas d'augmentation de données
- **Évaluation** : Pas de test sur données réelles

### Interprétation

Le CNN surpasse le MLP grâce à :
1. Préservation de la structure spatiale 2D
2. Détection hiérarchique de caractéristiques
3. Invariance locale par pooling
4. Filtrage naturel du bruit

**Conclusion du chapitre :** Le CNN démontre une supériorité claire sur le MLP avec 99.20% d'accuracy et une robustesse 64% supérieure aux perturbations.

---

# Conclusion

En conclusion, ce projet a mis en évidence la supériorité de l'architecture CNN sur le modèle MLP pour la classification des chiffres manuscrits du dataset MNIST. Avec une précision de 99.20% et une robustesse significativement accrue face aux perturbations comme le bruit et le flou, le CNN s'impose comme la solution la plus performante. Bien que nécessitant un temps d'entraînement plus long, sa capacité à exploiter la structure spatiale des images justifie ce coût supplémentaire. Ce travail a ainsi permis de valider l'efficacité des réseaux de neurones convolutionnels pour la vision par ordinateur et de maîtriser les étapes fondamentales d'un pipeline de Deep Learning.

---

# RÉFÉRENCES

**Dataset :**
- LeCun, Y., Cortes, C., & Burges, C. (1998). *The MNIST database of handwritten digits*. http://yann.lecun.com/exdb/mnist/

**Frameworks et librairies :**
- TensorFlow 2.x : https://www.tensorflow.org/
- Keras 3.x : https://keras.io/
- NumPy, Matplotlib, Seaborn, Scikit-learn

**Littérature scientifique :**
- Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.
- LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition*. Proceedings of the IEEE, 86(11), 2278-2324.
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet classification with deep convolutional neural networks*. NeurIPS.

---

# ANNEXES

**Code source :** 
- Repository GitHub : [lien vers repository]
- Jupyter Notebook : `notebooks/mnist_analysis.ipynb`
- Scripts Python : dossier `src/`

**Environnement technique :**
- Python 3.11
- TensorFlow 2.x
- Keras 3.x
- CUDA 11.x (pour entraînement GPU)

**Hyperparamètres détaillés :**
- Disponibles dans le code source (`src/models.py`, `src/train.py`)
- Logs d'entraînement sauvegardés dans `models/`

**Résultats complets :**
- Matrices de confusion : générées par `src/evaluate.py`
- Courbes d'apprentissage : sauvegardées dans `notebooks/`
- Tests de robustesse : résultats dans `src/robustness.py`

---

*Rapport rédigé par Nouhaila AKOUTAI & Chorouk RIHI — Décembre 2025*
