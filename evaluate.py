#!/usr/bin/env python3
"""
Evaluate trained ML models
"""
import numpy as np
import argparse
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from utils import (print_header, print_section, print_success, print_info,
                  load_csv_data, load_json, print_metrics)
from feature_extractor import FeatureExtractor
import config

try:
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Evaluate ML models')
    
    parser.add_argument('--model-path', type=str, required=True,
                       help='Path to saved model')
    parser.add_argument('--model-type', type=str, choices=['nn', 'rf', 'xgb'],
                       help='Model type (auto-detect from extension if not provided)')
    
    parser.add_argument('--original', type=str, default=None,
                       help='Path to test original CSV')
    parser.add_argument('--damaged', type=str, default=None,
                       help='Path to test damaged CSV')
    parser.add_argument('--repaired', type=str, default=None,
                       help='Path to test repaired CSV')
    parser.add_argument('--data-dir', type=str, default=config.DATA_DIR,
                       help='Directory containing test data')
    
    parser.add_argument('--norm-params', type=str, default=None,
                       help='Path to normalization parameters JSON')
    
    parser.add_argument('--output-dir', type=str, default=config.OUTPUT_DIR,
                       help='Output directory')
    
    return parser.parse_args()


def load_model(model_path, model_type=None):
    """Load trained model"""
    print_section("Loading Model")
    
    # Auto-detect model type
    if model_type is None:
        if model_path.endswith('.h5') or model_path.endswith('.keras'):
            model_type = 'nn'
        elif model_path.endswith('.pkl'):
            model_type = 'pkl'
    
    if model_type == 'nn':
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow required for neural network models")
        model = keras.models.load_model(model_path)
        print_success(f"Loaded Neural Network from {model_path}")
    else:
        model = joblib.load(model_path)
        print_success(f"Loaded model from {model_path}")
    
    return model, model_type


def evaluate_model(model, model_type, original, damaged, repaired, norm_params):
    """Evaluate model on test data"""
    print_section("Evaluating Model")
    
    # Extract features
    extractor = FeatureExtractor()
    result = extractor.extract_features_from_states(original, damaged, repaired)
    
    features = result['features'].reshape(1, -1)
    true_labels = np.array([[
        result['labels']['overall_score'],
        result['labels']['frequency_recovery'],
        result['labels']['mode_shape_match'],
        result['labels']['damping_recovery']
    ]])
    
    print_info(f"Extracted features: {features.shape}")
    
    # Normalize features
    if norm_params:
        mean = np.array(norm_params['mean'])
        std = np.array(norm_params['std'])
        features_norm = (features - mean) / std
    else:
        features_norm = features
        print_info("No normalization applied")
    
    # Predict
    if model_type == 'nn':
        predictions = model.predict(features_norm, verbose=0)
    else:
        predictions = model.predict(features_norm)
    
    # Display results
    print_section("Results")
    metric_names = ['Overall Score', 'Frequency Recovery', 'Mode Shape Match', 'Damping Recovery']
    
    print_info("\nPredictions vs Ground Truth:")
    print_info("-" * 60)
    print_info(f"{'Metric':<25} {'True':>10} {'Predicted':>10} {'Error':>10}")
    print_info("-" * 60)
    
    for i, name in enumerate(metric_names):
        true_val = true_labels[0, i]
        pred_val = predictions[0, i]
        error = abs(true_val - pred_val)
        print_info(f"{name:<25} {true_val:>10.4f} {pred_val:>10.4f} {error:>10.4f}")
    
    print_info("-" * 60)
    
    return predictions, true_labels, result


def plot_results(predictions, true_labels, output_dir):
    """Plot prediction results"""
    print_section("Generating Plots")
    
    metric_names = ['Overall', 'Frequency', 'Shape', 'Damping']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, (ax, name) in enumerate(zip(axes, metric_names)):
        true_val = true_labels[0, i]
        pred_val = predictions[0, i]
        
        # Bar plot
        x = ['Ground Truth', 'Prediction']
        y = [true_val, pred_val]
        colors = ['#2ecc71', '#3498db']
        
        bars = ax.bar(x, y, color=colors, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(f'{name} Score', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bar, val in zip(bars, y):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Add error
        error = abs(true_val - pred_val)
        ax.text(0.5, 0.05, f'Error: {error:.4f}',
               transform=ax.transAxes, ha='center',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'evaluation_results.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print_success(f"Saved plot to {plot_path}")
    plt.close()


def main():
    """Main evaluation pipeline"""
    args = parse_args()
    
    print_header("ML Model Evaluation")
    
    # Load model
    model, model_type = load_model(args.model_path, args.model_type)
    
    # Load normalization parameters
    norm_params = None
    if args.norm_params:
        norm_params = load_json(args.norm_params)
    else:
        # Try default location
        default_norm_path = os.path.join(config.MODELS_DIR, 'normalization_params.json')
        if os.path.exists(default_norm_path):
            norm_params = load_json(default_norm_path)
    
    # Load test data
    print_section("Loading Test Data")
    if args.original and args.damaged and args.repaired:
        original = load_csv_data(args.original)
        damaged = load_csv_data(args.damaged)
        repaired = load_csv_data(args.repaired)
    else:
        original = load_csv_data(os.path.join(args.data_dir, 'original.csv'))
        damaged = load_csv_data(os.path.join(args.data_dir, 'damaged.csv'))
        repaired = load_csv_data(os.path.join(args.data_dir, 'repaired.csv'))
    
    # Evaluate
    predictions, true_labels, feature_result = evaluate_model(
        model, model_type, original, damaged, repaired, norm_params
    )
    
    # Plot results
    plot_results(predictions, true_labels, args.output_dir)
    
    print_success("\nEvaluation complete!")


if __name__ == '__main__':
    main()
