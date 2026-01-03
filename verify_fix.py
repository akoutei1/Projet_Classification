import numpy as np
import tensorflow as tf
import sys
import os

# Add current directory to path to find src
sys.path.append(os.getcwd())

from src.evaluate import evaluate_model
import matplotlib.pyplot as plt

# Set non-interactive backend to avoid blocking (though evaluate_model calls plt.show())
# we might need to patch plt.show or use a backend that doesn't block if running in terminal?
# But assuming standard execution, it might pop up a window. 
# Better to mock plt.show to do nothing or close immediately.
import matplotlib
matplotlib.use('Agg') # Non-interactive backend

def mock_show():
    print("plt.show() called")

plt.show = mock_show

# Mock data
print("Generating mock data...")
X_test = np.random.rand(10, 784).astype(np.float32)
y_test = np.zeros((10, 10))
for i in range(10):
    y_test[i, i] = 1

# Mock model
print("Building mock model...")
inputs = tf.keras.Input(shape=(784,))
outputs = tf.keras.layers.Dense(10, activation='softmax')(inputs)
model = tf.keras.Model(inputs, outputs)

# Call evaluate_model without class_names (default None)
print("Testing evaluate_model with class_names=None...")
try:
    evaluate_model(model, X_test, y_test)
    print("Success! No TypeError.")
except TypeError as e:
    print(f"Failed with TypeError: {e}")
    if "NoneType" in str(e) and "len" in str(e):
        print("This is the reported error.")
    sys.exit(1)
except Exception as e:
    print(f"Failed with {type(e).__name__}: {e}")
    sys.exit(1)
