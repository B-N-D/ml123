#!/usr/bin/env python3
"""
Training pipeline for ML-based repair quality analyzer
"""
import numpy as np
import argparse
import os
from sklearn.model_selection import train_test_split
import joblib

from utils import (print_header, print_section, print_success, print_info, 
                  print_warning, load_csv_data, normalize_features, 
                  print_metrics, save_json, get_timestamp)
from feature_extractor import FeatureExtractor
from data_augmentation import DataAugmenter
from models import create_model
import config


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train ML models for repair quality prediction')
    
    parser.add_argument('--original', type=str, default=None,
                       help='Path to original state CSV')
    parser.add_argument('--damaged', type=str, default=None,
                       help='Path to damaged state CSV')
    parser.add_argument('--repaired', type=str, default=None,
                       help='Path to repaired state CSV')
    parser.add_argument('--data-dir', type=str, default=config.DATA_DIR,
                       help='Directory containing sample_data (default: ../python123/sample_data)')
    
    parser.add_argument('--augment', action='store_true',
                       help='Use data augmentation')
    parser.add_argument('--n-samples', type=int, default=config.N_AUGMENTED_SAMPLES,
                       help='Number of augmented samples to generate')
    
    parser.add_argument('--model', type=str, default='nn', choices=['nn', 'rf', 'xgb', 'all'],
                       help='Model type to train (nn=Neural Network, rf=Random Forest, xgb=XGBoost, all=train all)')
    
    parser.add_argument('--output-dir', type=str, default=config.OUTPUT_DIR,
                       help='Output directory for models and results')
    parser.add_argument('--models-dir', type=str, default=config.MODELS_DIR,
                       help='Directory to save trained models')
    
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


def load_data(args):
    """Load sensor data from CSV files"""
    print_section("Loading Data")
    
    # Determine file paths
    if args.original and args.damaged and args.repaired:
        original_path = args.original
        damaged_path = args.damaged
        repaired_path = args.repaired
    else:
        original_path = os.path.join(args.data_dir, 'original.csv')
        damaged_path = os.path.join(args.data_dir, 'damaged.csv')
        repaired_path = os.path.join(args.data_dir, 'repaired.csv')
    
    # Load CSVs
    original = load_csv_data(original_path)
    damaged = load_csv_data(damaged_path)
    repaired = load_csv_data(repaired_path)
    
    return original, damaged, repaired


def prepare_dataset(original, damaged, repaired, args):
    """Extract features and prepare training dataset"""
    
    # Feature extraction
    extractor = FeatureExtractor()
    result = extractor.extract_features_from_states(original, damaged, repaired)
    
    features = result['features'].reshape(1, -1)  # Single sample
    labels = np.array([[
        result['labels']['overall_score'],
        result['labels']['frequency_recovery'],
        result['labels']['mode_shape_match'],
        result['labels']['damping_recovery']
    ]])
    
    print_info(f"Base features shape: {features.shape}")
    print_info(f"Base labels: Overall={labels[0,0]:.3f}, Freq={labels[0,1]:.3f}, Shape={labels[0,2]:.3f}, Damp={labels[0,3]:.3f}")
    
    # Data augmentation
    if args.augment:
        augmenter = DataAugmenter(seed=args.seed)
        
        # Augment raw signals
        augmented_signals = augmenter.augment_dataset(original, damaged, repaired, args.n_samples)
        
        # Extract features from augmented signals
        all_features = []
        all_labels = []
        
        print_section("Extracting Features from Augmented Data")
        for i, (orig_aug, dmg_aug, rep_aug) in enumerate(augmented_signals):
            result_aug = extractor.extract_features_from_states(orig_aug, dmg_aug, rep_aug)
            
            feat_aug = result_aug['features'].reshape(1, -1)
            label_aug = np.array([[
                result_aug['labels']['overall_score'],
                result_aug['labels']['frequency_recovery'],
                result_aug['labels']['mode_shape_match'],
                result_aug['labels']['damping_recovery']
            ]])
            
            all_features.append(feat_aug)
            all_labels.append(label_aug)
            
            if (i + 1) % 50 == 0:
                print_info(f"  Processed {i + 1}/{len(augmented_signals)} augmented samples")
        
        features = np.vstack(all_features)
        labels = np.vstack(all_labels)
        
        print_success(f"Final dataset: {features.shape[0]} samples, {features.shape[1]} features")
    
    return features, labels, extractor


def train_model(model_type, X_train, y_train, X_val, y_val, args):
    """Train a single model"""
    print_header(f"Training {model_type.upper()} Model")
    
    # Create model
    model = create_model(model_type, input_dim=X_train.shape[1], output_dim=4)
    
    # Train
    if model_type == 'nn':
        history = model.train(X_train, y_train, X_val, y_val)
    elif model_type in ['rf', 'xgb']:
        if model_type == 'xgb':
            history = model.train(X_train, y_train, X_val, y_val)
        else:
            history = model.train(X_train, y_train)
    
    # Evaluate on validation set
    print_section("Validation Results")
    y_pred = model.predict(X_val)
    
    metrics = {}
    metric_names = ['Overall', 'Frequency', 'Shape', 'Damping']
    for i, name in enumerate(metric_names):
        print_info(f"\n{name} Score:")
        m = print_metrics(y_val[:, i], y_pred[:, i], prefix="  ")
        metrics[name.lower()] = m
    
    # Save model
    model_filename = f"{model_type}_model_{get_timestamp()}.pkl"
    model_path = os.path.join(args.models_dir, model_filename)
    
    if model_type == 'nn':
        model.save(model_path.replace('.pkl', '.h5'))
        print_success(f"Saved neural network to {model_path.replace('.pkl', '.h5')}")
    else:
        joblib.dump(model, model_path)
        print_success(f"Saved {model_type.upper()} model to {model_path}")
    
    return model, metrics, history


def main():
    """Main training pipeline"""
    args = parse_args()
    
    print_header("ML-Based Structural Repair Quality Analyzer - Training")
    print_info(f"Model: {args.model}")
    print_info(f"Augmentation: {'Enabled' if args.augment else 'Disabled'}")
    if args.augment:
        print_info(f"Augmented samples: {args.n_samples}")
    
    # Set random seed
    np.random.seed(args.seed)
    
    # Load data
    original, damaged, repaired = load_data(args)
    
    # Prepare dataset
    features, labels, extractor = prepare_dataset(original, damaged, repaired, args)
    
    # Normalize features
    print_section("Normalizing Features")
    features_norm, feat_mean, feat_std = normalize_features(features)
    print_info(f"Features normalized: mean=0, std=1")
    
    # Save normalization parameters
    norm_params = {
        'mean': feat_mean.tolist(),
        'std': feat_std.tolist()
    }
    save_json(norm_params, os.path.join(args.models_dir, 'normalization_params.json'))
    
    # Split data
    print_section("Splitting Dataset")
    X_train, X_val, y_train, y_val = train_test_split(
        features_norm, labels,
        test_size=config.TRAIN_CONFIG['test_split'],
        random_state=args.seed
    )
    print_info(f"Training set: {X_train.shape[0]} samples")
    print_info(f"Validation set: {X_val.shape[0]} samples")
    
    # Train models
    results = {}
    
    if args.model == 'all':
        model_types = ['rf', 'xgb', 'nn']
    else:
        model_types = [args.model]
    
    for model_type in model_types:
        try:
            model, metrics, history = train_model(
                model_type, X_train, y_train, X_val, y_val, args
            )
            results[model_type] = {
                'metrics': metrics,
                'history': history if isinstance(history, dict) else None
            }
        except Exception as e:
            print_warning(f"Failed to train {model_type}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save training results
    results_path = os.path.join(args.output_dir, f'training_results_{get_timestamp()}.json')
    
    # Convert numpy arrays to lists for JSON serialization
    results_json = {}
    for model_type, res in results.items():
        results_json[model_type] = {
            'metrics': {
                k: {kk: float(vv) if isinstance(vv, (np.floating, float)) else vv 
                    for kk, vv in v.items()}
                for k, v in res['metrics'].items()
            }
        }
        if res['history']:
            results_json[model_type]['history'] = res['history']
    
    save_json(results_json, results_path)
    
    # Summary
    print_header("Training Complete!")
    print_section("Summary")
    for model_type, res in results.items():
        print_info(f"\n{model_type.upper()} Model:")
        for metric_name, metric_vals in res['metrics'].items():
            r2 = metric_vals.get('r2', 0)
            print_info(f"  {metric_name}: R² = {r2:.4f}")
    
    print_success(f"\nAll models and results saved to:")
    print_info(f"  Models: {args.models_dir}")
    print_info(f"  Results: {args.output_dir}")


if __name__ == '__main__':
    main()
