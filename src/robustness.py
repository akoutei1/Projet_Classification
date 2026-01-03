"""
Robustness testing utilities for MNIST classification project.
Tests model performance under noise and blur perturbations.

Authors: Nouhaila AKOUTAI & Chorouk RIHI
"""

import numpy as np
import matplotlib.pyplot as plt
from skimage.util import random_noise
from scipy.ndimage import gaussian_filter


def add_gaussian_noise(images, noise_level=0.1):
    """
    Add Gaussian noise to images.
    
    Args:
        images: Input images (numpy array)
        noise_level: Standard deviation of noise (0.0 to 1.0)
    
    Returns:
        Noisy images (same shape as input)
    """
    noisy_images = np.zeros_like(images)
    for i in range(len(images)):
        noisy_images[i] = random_noise(images[i], mode='gaussian', 
                                       var=noise_level**2, clip=True)
    return noisy_images


def add_gaussian_blur(images, sigma=1.0):
    """
    Add Gaussian blur to images.
    
    Args:
        images: Input images (numpy array)
        sigma: Standard deviation for Gaussian kernel
    
    Returns:
        Blurred images (same shape as input)
    """
    blurred_images = np.zeros_like(images)
    for i in range(len(images)):
        blurred_images[i] = gaussian_filter(images[i], sigma=sigma)
    return blurred_images


def test_noise_robustness(model, X_test, y_test, preprocess_fn, 
                         noise_levels=[0.0, 0.05, 0.1, 0.15, 0.2, 0.25],
                         model_name="Model"):
    """
    Test model robustness against Gaussian noise.
    
    Args:
        model: Trained model
        X_test: Test images
        y_test: Test labels (one-hot encoded)
        preprocess_fn: Function to preprocess images for the model
        noise_levels: List of noise levels to test
        model_name: Name for display
    
    Returns:
        List of accuracies for each noise level
    """
    results = []
    
    print(f"\n{'='*60}")
    print(f"Testing {model_name} Robustness to Gaussian Noise")
    print(f"{'='*60}")
    
    for noise_level in noise_levels:
        # Add noise
        X_test_noisy = add_gaussian_noise(X_test, noise_level)
        
        # Preprocess
        X_test_processed, _ = preprocess_fn(X_test_noisy, X_test_noisy)
        
        # Evaluate
        loss, accuracy = model.evaluate(X_test_processed, y_test, verbose=0)
        results.append(accuracy)
        
        print(f"  Noise level {noise_level:.2f}: Accuracy = {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Calculate degradation
    baseline_acc = results[0]
    max_degradation = baseline_acc - min(results)
    print(f"\n  Baseline accuracy: {baseline_acc:.4f}")
    print(f"  Maximum degradation: {max_degradation:.4f} ({max_degradation*100:.2f}%)")
    
    return results


def test_blur_robustness(model, X_test, y_test, preprocess_fn,
                        blur_levels=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
                        model_name="Model"):
    """
    Test model robustness against Gaussian blur.
    
    Args:
        model: Trained model
        X_test: Test images
        y_test: Test labels (one-hot encoded)
        preprocess_fn: Function to preprocess images for the model
        blur_levels: List of blur sigma values to test
        model_name: Name for display
    
    Returns:
        List of accuracies for each blur level
    """
    results = []
    
    print(f"\n{'='*60}")
    print(f"Testing {model_name} Robustness to Gaussian Blur")
    print(f"{'='*60}")
    
    for blur_level in blur_levels:
        # Add blur
        X_test_blurred = add_gaussian_blur(X_test, sigma=blur_level)
        
        # Preprocess
        X_test_processed, _ = preprocess_fn(X_test_blurred, X_test_blurred)
        
        # Evaluate
        loss, accuracy = model.evaluate(X_test_processed, y_test, verbose=0)
        results.append(accuracy)
        
        print(f"  Blur sigma {blur_level:.2f}: Accuracy = {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Calculate degradation
    baseline_acc = results[0]
    max_degradation = baseline_acc - min(results)
    print(f"\n  Baseline accuracy: {baseline_acc:.4f}")
    print(f"  Maximum degradation: {max_degradation:.4f} ({max_degradation*100:.2f}%)")
    
    return results


def plot_robustness_results(noise_levels, noise_results_mlp, noise_results_cnn,
                           blur_levels, blur_results_mlp, blur_results_cnn):
    """
    Plot robustness test results for MLP vs CNN.
    
    Args:
        noise_levels: List of noise levels tested
        noise_results_mlp: MLP accuracies for noise
        noise_results_cnn: CNN accuracies for noise
        blur_levels: List of blur levels tested
        blur_results_mlp: MLP accuracies for blur
        blur_results_cnn: CNN accuracies for blur
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Noise robustness plot
    axes[0].plot(noise_levels, noise_results_mlp, marker='o', label='MLP', 
                linewidth=2, markersize=8, color='#E63946')
    axes[0].plot(noise_levels, noise_results_cnn, marker='s', label='CNN', 
                linewidth=2, markersize=8, color='#06AED5')
    axes[0].set_title('Robustness to Gaussian Noise', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Noise Level (variance)', fontsize=12)
    axes[0].set_ylabel('Accuracy', fontsize=12)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim([0, 1.05])
    
    # Blur robustness plot
    axes[1].plot(blur_levels, blur_results_mlp, marker='o', label='MLP', 
                linewidth=2, markersize=8, color='#E63946')
    axes[1].plot(blur_levels, blur_results_cnn, marker='s', label='CNN', 
                linewidth=2, markersize=8, color='#06AED5')
    axes[1].set_title('Robustness to Gaussian Blur', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Blur Level (sigma)', fontsize=12)
    axes[1].set_ylabel('Accuracy', fontsize=12)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1.05])
    
    plt.tight_layout()
    plt.show()
    
    # Print summary
    print("\n" + "="*60)
    print("ROBUSTNESS SUMMARY")
    print("="*60)
    print(f"\nNoise Robustness:")
    print(f"  MLP: {noise_results_mlp[0]:.4f} → {noise_results_mlp[-1]:.4f} "
          f"(Δ = {noise_results_mlp[0] - noise_results_mlp[-1]:.4f})")
    print(f"  CNN: {noise_results_cnn[0]:.4f} → {noise_results_cnn[-1]:.4f} "
          f"(Δ = {noise_results_cnn[0] - noise_results_cnn[-1]:.4f})")
    
    print(f"\nBlur Robustness:")
    print(f"  MLP: {blur_results_mlp[0]:.4f} → {blur_results_mlp[-1]:.4f} "
          f"(Δ = {blur_results_mlp[0] - blur_results_mlp[-1]:.4f})")
    print(f"  CNN: {blur_results_cnn[0]:.4f} → {blur_results_cnn[-1]:.4f} "
          f"(Δ = {blur_results_cnn[0] - blur_results_cnn[-1]:.4f})")
    
    # Determine winner
    noise_winner = "CNN" if (noise_results_cnn[0] - noise_results_cnn[-1]) < \
                            (noise_results_mlp[0] - noise_results_mlp[-1]) else "MLP"
    blur_winner = "CNN" if (blur_results_cnn[0] - blur_results_cnn[-1]) < \
                           (blur_results_mlp[0] - blur_results_mlp[-1]) else "MLP"
    
    print(f"\n✅ More robust to noise: {noise_winner}")
    print(f"✅ More robust to blur: {blur_winner}")


def visualize_perturbations(X_test, num_examples=5):
    """
    Visualize examples of noise and blur perturbations.
    
    Args:
        X_test: Test images
        num_examples: Number of examples to show
    """
    # Select random images
    indices = np.random.choice(len(X_test), num_examples, replace=False)
    
    fig, axes = plt.subplots(num_examples, 4, figsize=(12, 3*num_examples))
    
    for i, idx in enumerate(indices):
        img = X_test[idx]
        
        # Original
        axes[i, 0].imshow(img.squeeze(), cmap='gray')
        axes[i, 0].set_title('Original' if i == 0 else '')
        axes[i, 0].axis('off')
        
        # Noise (0.15)
        noisy = add_gaussian_noise(img[np.newaxis, ...], 0.15)[0]
        axes[i, 1].imshow(noisy.squeeze(), cmap='gray')
        axes[i, 1].set_title('Noise (0.15)' if i == 0 else '')
        axes[i, 1].axis('off')
        
        # Blur (1.5)
        blurred = add_gaussian_blur(img[np.newaxis, ...], 1.5)[0]
        axes[i, 2].imshow(blurred.squeeze(), cmap='gray')
        axes[i, 2].set_title('Blur (σ=1.5)' if i == 0 else '')
        axes[i, 2].axis('off')
        
        # Both
        both = add_gaussian_blur(add_gaussian_noise(img[np.newaxis, ...], 0.1), 1.0)[0]
        axes[i, 3].imshow(both.squeeze(), cmap='gray')
        axes[i, 3].set_title('Noise + Blur' if i == 0 else '')
        axes[i, 3].axis('off')
    
    plt.tight_layout()
    plt.show()
