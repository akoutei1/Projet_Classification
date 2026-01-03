import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def normalize_data(X):
    """
    Normalizes pixel values to be between 0 and 1.
    """
    return X.astype('float32') / 255.0

def preprocess_for_mlp(X_train, X_test):
    """
    Reshapes data for MLP (flattened).
    Returns:
        X_train_flat, X_test_flat
    """
    num_pixels = X_train.shape[1] * X_train.shape[2]
    X_train_flat = X_train.reshape((X_train.shape[0], num_pixels))
    X_test_flat = X_test.reshape((X_test.shape[0], num_pixels))
    return X_train_flat, X_test_flat

def preprocess_for_cnn(X_train, X_test):
    """
    Reshapes data for CNN (28x28x1).
    Returns:
        X_train_cnn, X_test_cnn
    """
    X_train_cnn = X_train.reshape((X_train.shape[0], 28, 28, 1))
    X_test_cnn = X_test.reshape((X_test.shape[0], 28, 28, 1))
    return X_train_cnn, X_test_cnn

def one_hot_encode(y_train, y_test, num_classes=10):
    """
    One-hot encodes the targets.
    """
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)
    return y_train_cat, y_test_cat

def create_validation_split(X_train, y_train, test_size=0.1, random_state=42):
    """
    Splits training data into train and validation sets.
    """
    X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
        X_train, y_train, test_size=test_size, random_state=random_state
    )
    return (X_train_split, y_train_split), (X_val_split, y_val_split)
