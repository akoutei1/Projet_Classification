import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

def plot_training_history(history):
    """
    Plots accuracy and loss curves for training and validation.
    """
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    # Accuracy Plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, 'bo-', label='Training acc')
    plt.plot(epochs, val_acc, 'r*-', label='Validation acc')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    # Loss Plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, 'bo-', label='Training loss')
    plt.plot(epochs, val_loss, 'r*-', label='Validation loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()

def evaluate_model(model, X_test, y_test, class_names=None):
    """
    Evaluates the model on test data and prints classification report.
    y_test: One-hot encoded
    """
    # Convert one-hot to index if necessary for sklearn
    y_true = np.argmax(y_test, axis=1)
    
    # Predict
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names if class_names is not None else 'auto', 
                yticklabels=class_names if class_names is not None else 'auto')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
    return y_true, y_pred

def plot_misclassified(X_test, y_true, y_pred, n=5):
    """
    Plots examples of misclassified images.
    Input X_test should be original shape (images) if possible, 
    or flattened needs to be reshaped for display.
    """
    misclassified_idxs = np.where(y_true != y_pred)[0]
    
    if len(misclassified_idxs) == 0:
        print("No misclassified samples found!")
        return

    plt.figure(figsize=(15, 3))
    for i, idx in enumerate(misclassified_idxs[:n]):
        plt.subplot(1, n, i + 1)
        
        # Handle shapes for display
        img = X_test[idx]
        if img.ndim == 1: # Flattened MLP input
            img = img.reshape(28, 28)
        elif img.shape[-1] == 1: # CNN input
            img = img.reshape(28, 28)
            
        plt.imshow(img, cmap='gray')
        plt.title(f"True: {y_true[idx]}, Pred: {y_pred[idx]}")
        plt.axis('off')
    
    plt.suptitle("Misclassified Examples")
    plt.tight_layout()
    plt.show()
