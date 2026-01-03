"""
Comparison utilities for MNIST classification project.
Creates comparison tables and visualizations for model performance.

Authors: Nouhaila AKOUTAI & Chorouk RIHI
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import time


def get_model_size(model_path):
    """
    Get model file size in MB.
    
    Args:
        model_path: Path to saved model file
    
    Returns:
        Size in MB
    """
    if os.path.exists(model_path):
        size_bytes = os.path.getsize(model_path)
        size_mb = size_bytes / (1024 * 1024)
        return size_mb
    return 0.0


def measure_inference_time(model, X_test, num_iterations=100):
    """
    Measure average inference time per image.
    
    Args:
        model: Trained model
        X_test: Test images
        num_iterations: Number of iterations for averaging
    
    Returns:
        Average time in milliseconds per image
    """
    # Warmup
    _ = model.predict(X_test[:10], verbose=0)
    
    # Measure
    times = []
    for _ in range(num_iterations):
        start = time.time()
        _ = model.predict(X_test[:100], verbose=0)
        end = time.time()
        times.append((end - start) / 100)  # Per image
    
    avg_time_ms = np.mean(times) * 1000
    return avg_time_ms


def create_comparison_table(mlp_metrics, cnn_metrics, 
                           mlp_model_path='../models/mlp_baseline.keras',
                           cnn_model_path='../models/cnn_main.keras'):
    """
    Create a comprehensive comparison table between MLP and CNN.
    
    Args:
        mlp_metrics: Dictionary with MLP metrics
                     {'accuracy', 'precision', 'recall', 'f1', 'train_time'}
        cnn_metrics: Dictionary with CNN metrics
                     {'accuracy', 'precision', 'recall', 'f1', 'train_time'}
        mlp_model_path: Path to saved MLP model
        cnn_model_path: Path to saved CNN model
    
    Returns:
        pandas DataFrame with comparison
    """
    # Get model sizes
    mlp_size = get_model_size(mlp_model_path)
    cnn_size = get_model_size(cnn_model_path)
    
    # Create comparison data
    comparison_data = {
        'Metric': [
            'Accuracy (%)',
            'Precision (macro)',
            'Recall (macro)',
            'F1-Score (macro)',
            'Model Size (MB)',
            'Training Time (s)',
        ],
        'MLP Baseline': [
            f"{mlp_metrics['accuracy']*100:.2f}",
            f"{mlp_metrics['precision']:.4f}",
            f"{mlp_metrics['recall']:.4f}",
            f"{mlp_metrics['f1']:.4f}",
            f"{mlp_size:.2f}",
            f"{mlp_metrics.get('train_time', 0):.1f}",
        ],
        'CNN Main': [
            f"{cnn_metrics['accuracy']*100:.2f}",
            f"{cnn_metrics['precision']:.4f}",
            f"{cnn_metrics['recall']:.4f}",
            f"{cnn_metrics['f1']:.4f}",
            f"{cnn_size:.2f}",
            f"{cnn_metrics.get('train_time', 0):.1f}",
        ]
    }
    
    df = pd.DataFrame(comparison_data)
    
    # Add winner column
    winners = []
    for i, metric in enumerate(comparison_data['Metric']):
        mlp_val = float(comparison_data['MLP Baseline'][i])
        cnn_val = float(comparison_data['CNN Main'][i])
        
        if 'Size' in metric or 'Time' in metric:
            # Lower is better
            winner = 'MLP' if mlp_val < cnn_val else 'CNN'
        else:
            # Higher is better
            winner = 'MLP' if mlp_val > cnn_val else 'CNN'
        
        winners.append(winner)
    
    df['Winner'] = winners
    
    return df


def display_comparison_table(df):
    """
    Display comparison table with nice formatting.
    
    Args:
        df: Comparison DataFrame
    """
    print("\n" + "="*80)
    print("MODEL COMPARISON: MLP vs CNN")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    
    # Count wins
    mlp_wins = (df['Winner'] == 'MLP').sum()
    cnn_wins = (df['Winner'] == 'CNN').sum()
    
    print(f"\nScore: MLP {mlp_wins} - {cnn_wins} CNN")
    
    if cnn_wins > mlp_wins:
        print("✅ Overall Winner: CNN")
    elif mlp_wins > cnn_wins:
        print("✅ Overall Winner: MLP")
    else:
        print("🤝 Tie!")


def plot_metrics_comparison(mlp_metrics, cnn_metrics):
    """
    Create bar plots comparing MLP and CNN metrics.
    
    Args:
        mlp_metrics: Dictionary with MLP metrics
        cnn_metrics: Dictionary with CNN metrics
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    mlp_values = [mlp_metrics[m] for m in metrics]
    cnn_values = [cnn_metrics[m] for m in metrics]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    bars1 = ax.bar(x - width/2, mlp_values, width, label='MLP', color='#E63946')
    bars2 = ax.bar(x + width/2, cnn_values, width, label='CNN', color='#06AED5')
    
    ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('MLP vs CNN - Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0.9, 1.0])
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.4f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=9)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    plt.show()


def create_summary_report(mlp_metrics, cnn_metrics, 
                         noise_results_mlp, noise_results_cnn,
                         blur_results_mlp, blur_results_cnn):
    """
    Create a comprehensive summary report.
    
    Args:
        mlp_metrics: MLP performance metrics
        cnn_metrics: CNN performance metrics
        noise_results_mlp: MLP noise robustness results
        noise_results_cnn: CNN noise robustness results
        blur_results_mlp: MLP blur robustness results
        blur_results_cnn: CNN blur robustness results
    
    Returns:
        Formatted summary string
    """
    report = []
    report.append("\n" + "="*80)
    report.append("FINAL SUMMARY REPORT - MNIST CLASSIFICATION")
    report.append("="*80)
    
    # Performance
    report.append("\n1. PERFORMANCE METRICS")
    report.append("-" * 80)
    report.append(f"  MLP Baseline:")
    report.append(f"    - Accuracy:  {mlp_metrics['accuracy']*100:.2f}%")
    report.append(f"    - F1-Score:  {mlp_metrics['f1']:.4f}")
    report.append(f"\n  CNN Main:")
    report.append(f"    - Accuracy:  {cnn_metrics['accuracy']*100:.2f}%")
    report.append(f"    - F1-Score:  {cnn_metrics['f1']:.4f}")
    
    improvement = (cnn_metrics['accuracy'] - mlp_metrics['accuracy']) * 100
    report.append(f"\n  📊 CNN Improvement: +{improvement:.2f}%")
    
    # Robustness
    report.append("\n2. ROBUSTNESS ANALYSIS")
    report.append("-" * 80)
    
    mlp_noise_drop = (noise_results_mlp[0] - noise_results_mlp[-1]) * 100
    cnn_noise_drop = (noise_results_cnn[0] - noise_results_cnn[-1]) * 100
    report.append(f"  Noise Degradation:")
    report.append(f"    - MLP: -{mlp_noise_drop:.2f}%")
    report.append(f"    - CNN: -{cnn_noise_drop:.2f}%")
    
    mlp_blur_drop = (blur_results_mlp[0] - blur_results_mlp[-1]) * 100
    cnn_blur_drop = (blur_results_cnn[0] - blur_results_cnn[-1]) * 100
    report.append(f"\n  Blur Degradation:")
    report.append(f"    - MLP: -{mlp_blur_drop:.2f}%")
    report.append(f"    - CNN: -{cnn_blur_drop:.2f}%")
    
    # Conclusion
    report.append("\n3. CONCLUSION")
    report.append("-" * 80)
    report.append(f"  ✅ CNN outperforms MLP in accuracy (+{improvement:.2f}%)")
    
    if cnn_noise_drop < mlp_noise_drop:
        report.append(f"  ✅ CNN is more robust to noise")
    else:
        report.append(f"  ⚠️  MLP is more robust to noise")
    
    if cnn_blur_drop < mlp_blur_drop:
        report.append(f"  ✅ CNN is more robust to blur")
    else:
        report.append(f"  ⚠️  MLP is more robust to blur")
    
    report.append("\n" + "="*80)
    
    return "\n".join(report)


def save_results_to_csv(df, filename='../results/model_comparison.csv'):
    """
    Save comparison table to CSV file.
    
    Args:
        df: Comparison DataFrame
        filename: Output CSV filename
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    df.to_csv(filename, index=False)
    print(f"\n✅ Results saved to: {filename}")
