"""
Visualization utilities for MNIST classification project.
Includes functions for plotting learning curves and model comparisons.

Authors: Nouhaila AKOUTAI & Chorouk RIHI
"""

import matplotlib.pyplot as plt
import numpy as np


def plot_learning_curves(history, model_name="Model"):
    """
    Plot training and validation loss/accuracy curves.
    
    Args:
        history: Keras History object from model.fit()
        model_name: Name of the model for the plot title
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curve
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2, color='#2E86AB')
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='#A23B72')
    axes[0].set_title(f'{model_name} - Loss Evolution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curve
    axes[1].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2, color='#2E86AB')
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2, color='#A23B72')
    axes[1].set_title(f'{model_name} - Accuracy Evolution', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print final metrics
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    
    print(f"\n{model_name} - Final Metrics:")
    print(f"  Train Loss: {final_train_loss:.4f} | Val Loss: {final_val_loss:.4f}")
    print(f"  Train Acc:  {final_train_acc:.4f} | Val Acc:  {final_val_acc:.4f}")
    
    # Check for overfitting
    if final_train_acc - final_val_acc > 0.05:
        print(f"  ⚠️  Warning: Possible overfitting detected (gap: {final_train_acc - final_val_acc:.4f})")
    else:
        print(f"  ✅ Good generalization (gap: {final_train_acc - final_val_acc:.4f})")


def plot_comparison_curves(history_mlp, history_cnn):
    """
    Plot comparison of MLP vs CNN learning curves.
    
    Args:
        history_mlp: History object from MLP training
        history_cnn: History object from CNN training
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # MLP Loss
    axes[0, 0].plot(history_mlp.history['loss'], label='Train', linewidth=2)
    axes[0, 0].plot(history_mlp.history['val_loss'], label='Validation', linewidth=2)
    axes[0, 0].set_title('MLP - Loss', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # MLP Accuracy
    axes[0, 1].plot(history_mlp.history['accuracy'], label='Train', linewidth=2)
    axes[0, 1].plot(history_mlp.history['val_accuracy'], label='Validation', linewidth=2)
    axes[0, 1].set_title('MLP - Accuracy', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # CNN Loss
    axes[1, 0].plot(history_cnn.history['loss'], label='Train', linewidth=2)
    axes[1, 0].plot(history_cnn.history['val_loss'], label='Validation', linewidth=2)
    axes[1, 0].set_title('CNN - Loss', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # CNN Accuracy
    axes[1, 1].plot(history_cnn.history['accuracy'], label='Train', linewidth=2)
    axes[1, 1].plot(history_cnn.history['val_accuracy'], label='Validation', linewidth=2)
    axes[1, 1].set_title('CNN - Accuracy', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_misclassified_examples(model, X_test, y_test, y_pred, num_examples=10):
    """
    Visualize misclassified examples.
    
    Args:
        model: Trained model
        X_test: Test images
        y_test: True labels
        y_pred: Predicted labels
        num_examples: Number of examples to show
    """
    # Find misclassified indices
    misclassified_idx = np.where(y_test != y_pred)[0]
    
    if len(misclassified_idx) == 0:
        print("No misclassified examples found!")
        return
    
    # Select random misclassified examples
    num_examples = min(num_examples, len(misclassified_idx))
    selected_idx = np.random.choice(misclassified_idx, num_examples, replace=False)
    
    # Plot
    cols = 5
    rows = (num_examples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.flatten() if num_examples > 1 else [axes]
    
    for i, idx in enumerate(selected_idx):
        if X_test[idx].shape[-1] == 1:
            axes[i].imshow(X_test[idx].squeeze(), cmap='gray')
        else:
            axes[i].imshow(X_test[idx], cmap='gray')
        axes[i].set_title(f'True: {y_test[idx]} | Pred: {y_pred[idx]}', 
                         color='red', fontweight='bold')
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_examples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\nShowing {num_examples} misclassified examples out of {len(misclassified_idx)} total errors")
