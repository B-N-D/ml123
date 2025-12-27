#!/usr/bin/env python3
"""
Compare ML approach with traditional physics-based approach
"""
import numpy as np
import argparse
import os
import sys
import subprocess
import joblib
import matplotlib.pyplot as plt
import json

from utils import (print_header, print_section, print_success, print_info, 
                  print_warning, load_csv_data, load_json)
from feature_extractor import FeatureExtractor
import config

try:
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Compare ML vs Traditional approach')
    
    parser.add_argument('--ml-model', type=str, required=True,
                       help='Path to trained ML model')
    parser.add_argument('--model-type', type=str, choices=['nn', 'rf', 'xgb'],
                       help='ML model type')
    
    parser.add_argument('--original', type=str, default=None,
                       help='Path to original CSV')
    parser.add_argument('--damaged', type=str, default=None,
                       help='Path to damaged CSV')
    parser.add_argument('--repaired', type=str, default=None,
                       help='Path to repaired CSV')
    parser.add_argument('--data-dir', type=str, default=config.DATA_DIR,
                       help='Data directory')
    
    parser.add_argument('--traditional-script', type=str, 
                       default='../python123/repair_analyzer.py',
                       help='Path to traditional analyzer script')
    
    parser.add_argument('--norm-params', type=str, default=None,
                       help='Path to normalization parameters')
    
    parser.add_argument('--output-dir', type=str, default=config.OUTPUT_DIR,
                       help='Output directory')
    
    return parser.parse_args()


def run_traditional_analysis(script_path, original_path, damaged_path, repaired_path, output_dir):
    """Run traditional physics-based analysis"""
    print_section("Running Traditional Analysis")
    
    try:
        # Run the traditional analyzer
        output_prefix = os.path.join(output_dir, 'traditional')
        cmd = [
            'python3', script_path,
            '--original', original_path,
            '--damaged', damaged_path,
            '--repaired', repaired_path,
            '--fs', str(config.SAMPLING_RATE),
            '--min-freq', str(config.MIN_FREQ),
            '--max-freq', str(config.MAX_FREQ),
            '--output-prefix', output_prefix,
            '--output-dir', output_dir
        ]
        
        print_info(f"Running: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        
        if result.returncode != 0:
            print_warning(f"Traditional analysis failed: {result.stderr}")
            return None
        
        # Load results
        json_path = f"{output_prefix}.json"
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                results = json.load(f)
            print_success("Traditional analysis complete")
            return results
        else:
            print_warning("Traditional results JSON not found")
            return None
            
    except Exception as e:
        print_warning(f"Failed to run traditional analysis: {e}")
        return None


def run_ml_analysis(model_path, model_type, original, damaged, repaired, norm_params):
    """Run ML-based analysis"""
    print_section("Running ML Analysis")
    
    # Load model
    if model_type is None:
        if model_path.endswith('.h5') or model_path.endswith('.keras'):
            model_type = 'nn'
    
    if model_type == 'nn':
        model = keras.models.load_model(model_path)
    else:
        model = joblib.load(model_path)
    
    print_success(f"Loaded {model_type.upper()} model")
    
    # Extract features
    extractor = FeatureExtractor()
    result = extractor.extract_features_from_states(original, damaged, repaired)
    
    features = result['features'].reshape(1, -1)
    
    # Normalize
    if norm_params:
        mean = np.array(norm_params['mean'])
        std = np.array(norm_params['std'])
        features = (features - mean) / std
    
    # Predict
    if model_type == 'nn':
        predictions = model.predict(features, verbose=0)
    else:
        predictions = model.predict(features)
    
    ml_results = {
        'overall_score': float(predictions[0, 0]),
        'frequency_recovery': float(predictions[0, 1]),
        'mode_shape_match': float(predictions[0, 2]),
        'damping_recovery': float(predictions[0, 3]),
    }
    
    print_success("ML analysis complete")
    return ml_results


def compare_results(traditional, ml_results, output_dir):
    """Compare and visualize results"""
    print_section("Comparing Results")
    
    if traditional is None:
        print_warning("Cannot compare - traditional results unavailable")
        return
    
    # Extract traditional scores
    trad_scores = {
        'overall_score': traditional.get('quality_assessment', {}).get('overall_score', 0),
        'frequency_recovery': traditional.get('quality_assessment', {}).get('breakdown', {}).get('frequency_recovery', 0),
        'mode_shape_match': traditional.get('quality_assessment', {}).get('breakdown', {}).get('mode_shape_match', 0),
        'damping_recovery': traditional.get('quality_assessment', {}).get('breakdown', {}).get('damping_recovery', 0),
    }
    
    # Print comparison
    print_info("\n" + "="*70)
    print_info(f"{'Metric':<30} {'Traditional':>15} {'ML':>15} {'Difference':>15}")
    print_info("="*70)
    
    for metric in ['overall_score', 'frequency_recovery', 'mode_shape_match', 'damping_recovery']:
        trad_val = trad_scores[metric]
        ml_val = ml_results[metric]
        diff = ml_val - trad_val
        
        metric_name = metric.replace('_', ' ').title()
        print_info(f"{metric_name:<30} {trad_val:>15.4f} {ml_val:>15.4f} {diff:>15.4f}")
    
    print_info("="*70)
    
    # Calculate average absolute difference
    avg_diff = np.mean([abs(ml_results[m] - trad_scores[m]) for m in trad_scores.keys()])
    print_info(f"\nAverage Absolute Difference: {avg_diff:.4f}")
    
    # Plot comparison
    plot_comparison(trad_scores, ml_results, output_dir)
    
    return trad_scores, ml_results


def plot_comparison(traditional, ml_results, output_dir):
    """Plot comparison chart"""
    print_section("Generating Comparison Plot")
    
    metrics = ['Overall Score', 'Frequency Recovery', 'Mode Shape Match', 'Damping Recovery']
    trad_vals = [traditional['overall_score'], traditional['frequency_recovery'],
                 traditional['mode_shape_match'], traditional['damping_recovery']]
    ml_vals = [ml_results['overall_score'], ml_results['frequency_recovery'],
               ml_results['mode_shape_match'], ml_results['damping_recovery']]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    bars1 = ax.bar(x - width/2, trad_vals, width, label='Traditional (Physics-Based)',
                   color='#e74c3c', alpha=0.8, edgecolor='black')
    bars2 = ax.bar(x + width/2, ml_vals, width, label='ML (Hybrid Neural Network)',
                   color='#3498db', alpha=0.8, edgecolor='black')
    
    ax.set_xlabel('Metric', fontsize=13, fontweight='bold')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Traditional vs ML Approach: Repair Quality Assessment', 
                fontsize=15, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.set_ylim([0, 1.1])
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add difference annotations
    for i, (t, m) in enumerate(zip(trad_vals, ml_vals)):
        diff = m - t
        y_pos = max(t, m) + 0.05
        color = 'green' if abs(diff) < 0.05 else 'orange'
        ax.text(i, y_pos, f'Δ={diff:+.3f}',
               ha='center', fontsize=9, color=color, fontweight='bold')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'comparison_plot.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print_success(f"Saved comparison plot to {plot_path}")
    plt.close()


def main():
    """Main comparison pipeline"""
    args = parse_args()
    
    print_header("Traditional vs ML Approach Comparison")
    
    # Determine data paths
    if args.original and args.damaged and args.repaired:
        original_path = args.original
        damaged_path = args.damaged
        repaired_path = args.repaired
    else:
        original_path = os.path.join(args.data_dir, 'original.csv')
        damaged_path = os.path.join(args.data_dir, 'damaged.csv')
        repaired_path = os.path.join(args.data_dir, 'repaired.csv')
    
    # Load data for ML
    print_section("Loading Data")
    original = load_csv_data(original_path)
    damaged = load_csv_data(damaged_path)
    repaired = load_csv_data(repaired_path)
    
    # Load normalization parameters
    norm_params = None
    if args.norm_params:
        norm_params = load_json(args.norm_params)
    else:
        default_path = os.path.join(config.MODELS_DIR, 'normalization_params.json')
        if os.path.exists(default_path):
            norm_params = load_json(default_path)
    
    # Run both analyses
    traditional_results = run_traditional_analysis(
        args.traditional_script, original_path, damaged_path, repaired_path, args.output_dir
    )
    
    ml_results = run_ml_analysis(
        args.ml_model, args.model_type, original, damaged, repaired, norm_params
    )
    
    # Compare
    compare_results(traditional_results, ml_results, args.output_dir)
    
    print_success("\nComparison complete!")
    print_info(f"Results saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
