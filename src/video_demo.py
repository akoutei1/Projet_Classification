import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf  # Correction ici
from tensorflow import keras
from tensorflow.keras.datasets import mnist

# --- Configuration ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'cnn_main.keras')

def load_data():

    print("Chargement des données MNIST...")
    (_, _), (x_test, y_test) = mnist.load_data()
    x_test = x_test.astype('float32') / 255.0
    # Reshape pour le CNN (ajout du canal)
    x_test = np.expand_dims(x_test, -1)
    return x_test, y_test

def main():
    # 1. Vérifier si le modèle existe
    if not os.path.exists(MODEL_PATH):
        print(f"ERREUR: Le fichier modèle n'a pas été trouvé à : {MODEL_PATH}")
        print("Vérifiez que vous avez bien entraîné le modèle et qu'il est sauvegardé dans le dossier 'models'.")
        return

    # 2. Charger le modèle
    print(f"Chargement du modèle depuis {MODEL_PATH}...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:

        print(f"Erreur lors du chargement du modèle: {e}")
        return

    # 3. Charger les données
    x_test, y_test = load_data()
    print("Données chargées. Lancement de la démo...")

    # 4. Interface Interactive
    fig, ax = plt.subplots(figsize=(6, 6))
    plt.subplots_adjust(bottom=0.2)
    
    current_idx = [0] # Liste mutable pour stocker l'index actuel

    def show_prediction(event=None):
        # Choisir une image aléatoire
        idx = np.random.randint(0, len(x_test))
        image = x_test[idx]
        true_label = y_test[idx]

        # Faire la prédiction (ajouter dimension batch)
        pred_probs = model.predict(np.expand_dims(image, 0), verbose=0)[0]
        pred_label = np.argmax(pred_probs)
        confidence = np.max(pred_probs) * 100

        # Affichage
        ax.clear()
        ax.imshow(image.squeeze(), cmap='gray')
        
        # Couleur du titre : Vert si correct, Rouge si erreur
        color = 'green' if pred_label == true_label else 'red'
        
        title_text = (f"Vrai: {true_label}  |  Prédiction: {pred_label}\n"
                      f"Confiance: {confidence:.2f}%")
        
        ax.set_title(title_text, color=color, fontsize=14, fontweight='bold')
        ax.axis('off')
        
        txt = "Appuyez sur [ESPACE] pour une nouvelle image\nFermez la fenêtre pour quitter."
        fig.text(0.5, 0.05, txt, ha='center', fontsize=10, color='gray')
        
        plt.draw()

    # Lier l'événement touche clavier
    def on_key(event):
        if event.key == ' ':
            show_prediction()

    fig.canvas.mpl_connect('key_press_event', on_key)
    
    # Afficher la première image
    show_prediction()
    
    print("\n--- INSTRUCTIONS ---")
    print("Une fenêtre graphique doit s'ouvrir.")
    print("Appuyez sur la barre d'ESPACE pour tester une nouvelle image.")
    print("Fermez la fenêtre pour terminer.")
    
    plt.show()

if __name__ == "__main__":
    main()
