import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg') # Non-interactive
import matplotlib.pyplot as plt

# Mock show
plt.show = lambda: print("plt.show() called")

# Add current directory
sys.path.append(os.getcwd())

from src.evaluate import evaluate_model

class MockModel:
    def predict(self, X):
        # Return probabilities summing to 1
        probs = np.random.rand(len(X), 10)
        return probs / probs.sum(axis=1, keepdims=True)

X_test = np.random.rand(10, 784)
y_test = np.zeros((10, 10))
for i in range(10): y_test[i, i] = 1

print("Running evaluate_model check...")
try:
    evaluate_model(MockModel(), X_test, y_test, class_names=None)
    print("Success: evaluate_model finished without TypeError.")
except TypeError as e:
    print(f"Caught TypeError: {e}")
    if "'NoneType' has no len" in str(e):
        print("FAIL: The specific NoneType len error persists.")
    sys.exit(1)
except Exception as e:
    print(f"Caught unexpected exception: {e}")
    # If it's not the target error, we might consider if it passed the critical point
    # but clean run is better.
    sys.exit(1)
