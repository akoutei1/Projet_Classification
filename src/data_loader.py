import tensorflow as tf
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def load_data():
    """
    Loads the MNIST dataset.
    Returns:
        (X_train, y_train), (X_test, y_test)
    """
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    print(f"Loaded MNIST data: Train={X_train.shape}, Test={X_test.shape}")
    return (X_train, y_train), (X_test, y_test)

def plot_class_distribution(y_train, title="Class Distribution in Training Set"):
    """
    Plots the count of each class in the training set.
    """
    unique, counts = np.unique(y_train, return_counts=True)
    plt.figure(figsize=(10, 5))
    sns.barplot(x=unique, y=counts, palette="viridis")
    plt.title(title)
    plt.xlabel("Digit Class")
    plt.ylabel("Count")
    plt.xticks(unique)
    plt.show()

def plot_sample_images(X, y, n=10):
    """
    Plots sample images for each class.
    """
    plt.figure(figsize=(15, 5))
    for i in range(n):
        idx = np.where(y == i)[0][0]  # Find first index of digit i
        plt.subplot(2, 5, i + 1)
        plt.imshow(X[idx], cmap='gray')
        plt.title(f"Label: {y[idx]}")
        plt.axis('off')
    plt.tight_layout()
    plt.show()

def plot_pixel_heatmap(X, y):
    """
    Plots the average pixel intensity for each digit class.
    """
    plt.figure(figsize=(12, 6))
    for i in range(10):
        # Calculate mean image for digit i
        mean_img = np.mean(X[y == i], axis=0)
        plt.subplot(2, 5, i + 1)
        plt.imshow(mean_img, cmap='hot')
        plt.title(f"Digit {i}")
        plt.axis('off')
    plt.suptitle("Average Pixel Intensity per Class")
    plt.tight_layout()
    plt.show()
