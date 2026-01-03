from src.data_loader import load_data
from src.preprocessing import normalize_data, preprocess_for_mlp, preprocess_for_cnn, one_hot_encode, create_validation_split
from src.models import build_mlp_model, build_cnn_model
from src.train import train_model
from src.evaluate import evaluate_model
import numpy as np
import os

def main():
    print("=== Step 1: Data Loading ===")
    (X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = load_data()
    
    print("\n=== Step 2: Preprocessing ===")
    # Normalize
    X_train_norm = normalize_data(X_train_raw)
    X_test_norm = normalize_data(X_test_raw)
    
    # Split Validation
    (X_train_split, y_train_split), (X_val_split, y_val_split) = create_validation_split(X_train_norm, y_train_raw)
    
    # One-hot encode
    y_train_cat, y_test_cat = one_hot_encode(y_train_split, y_test_raw)
    y_val_cat, _ = one_hot_encode(y_val_split, y_test_raw) # Dummy 2nd return
    
    print(f"Train Raw: {X_train_split.shape}, Val Raw: {X_val_split.shape}")

    # === MLP Pipeline ===
    print("\n=== Step 3: MLP Baseline ===")
    X_train_mlp, X_test_mlp = preprocess_for_mlp(X_train_split, X_test_raw) # Note: using X_test_raw for shape consistency check
    X_val_mlp, _ = preprocess_for_mlp(X_val_split, X_test_raw)
    
    # Re-normalize flattened (since we passed raw/split above, logic might be mixed. 
    # Better: Preprocess shapes FIRST, then normalize? 
    # My utils do: normalize first (returns float32), then reshape.
    # So X_train_mlp is already float32.
    # Wait, preprocess_for_mlp takes data. normalize_data returns data.
    X_train_mlp, _ = preprocess_for_mlp(X_train_split, X_train_split) # Just to get shape
    X_val_mlp, _ = preprocess_for_mlp(X_val_split, X_val_split)
    X_test_mlp, _ = preprocess_for_mlp(X_test_norm, X_test_norm)

    mlp_model = build_mlp_model(input_shape=(784,))
    # Train for just 1 epoch to verify pipeline
    train_model(mlp_model, X_train_mlp, y_train_cat, X_val_mlp, y_val_cat, epochs=1, batch_size=128, model_save_path="models/mlp_test.keras")

    # === CNN Pipeline ===
    print("\n=== Step 4: CNN Main ===")
    X_train_cnn, _ = preprocess_for_cnn(X_train_split, X_train_split)
    X_val_cnn, _ = preprocess_for_cnn(X_val_split, X_val_split)
    X_test_cnn, _ = preprocess_for_cnn(X_test_norm, X_test_norm)

    cnn_model = build_cnn_model(input_shape=(28, 28, 1))
    # Train for 1 epoch
    train_model(cnn_model, X_train_cnn, y_train_cat, X_val_cnn, y_val_cat, epochs=1, batch_size=64, model_save_path="models/cnn_test.keras")
    
    print("\n=== Pipeline Verification Complete ===")

if __name__ == "__main__":
    main()
