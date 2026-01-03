# Mini-projet 2 — Classification de chiffres manuscrits (MNIST)

**Binôme :**
*   Nohayla AKOUTEI
*   Chorouk RIHI
*   Houda AMZIANE

## Objectif
Développer et comparer des modèles de Deep Learning (MLP vs CNN) pour la classification d'images de chiffres manuscrits (dataset MNIST).

## Structure du Projet
*   `src/`: Code source Python (chargement données, modèles, entraînement).
*   `notebooks/`: Notebooks Jupyter pour l'analyse et l'exécution interactive.
*   `models/`: Sauvegarde des modèles entraînés.
*   `outputs/`: Graphiques et résultats générés.

## Installation (Pour vos camarades)

1.  **Cloner le projet** (ou télécharger le ZIP).
2.  **Créer un environnement virtuel** (recommandé) :
    ```bash
    python -m venv venv
    .\venv\Scripts\Activate
    ```
3.  **Installer les dépendances** :
    ```bash
    pip install -r requirements.txt
    ```

## Utilisation

### 1. Démonstration Rapide (Recommandé)
Lancez le script de démo pour voir le modèle en action :
```bash
python src/video_demo.py
```

### 2. Analyse Complète
Ouvrir le notebook principal :
```bash
jupyter notebook notebooks/mnist_classification.ipynb
```
