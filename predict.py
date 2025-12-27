#!/usr/bin/env python3
"""
Predict repair quality on new data using trained model
"""
import numpy as np
import argparse
import os
import joblib

from utils import (print_header, print_section, print_success, print_info,
                  load_csv_data, load_json, save_json)
from feature_extractor import FeatureExtractor
import config

try:
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Predict repair quality using trained model')
    
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--model-type', type=str, choices=['nn', 'rf', 'xgb'],
                       help='Model type (auto-detect if not provided)')
    
    parser.add_argument('--original', type=str, required=True,
                       help='Path to original state CSV')
    parser.add_argument('--damaged', type=str, required=True,
                       help='Path to damaged state CSV')
    parser.add_argument('--repaired', type=str, required=True,
                       help='Path to repaired state CSV')
    
    parser.add_argument('--norm-params', type=str, default=None,
                       help='Path to normalization parameters')
    
    parser.add_argument('--output', type=str, default=None,
                       help='Output JSON file for predictions')
    
    return parser.parse_args()


def predict(model_path, model_type, original, damaged, repaired, norm_params):
    """Run prediction"""
    print_section("Loading Model")
    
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
    print_section("Extracting Features")
    extractor = FeatureExtractor()
    result = extractor.extract_features_from_states(original, damaged, repaired)
    
    features = result['features'].reshape(1, -1)
    print_info(f"Features shape: {features.shape}")
    
    # Normalize
    if norm_params:
        mean = np.array(norm_params['mean'])
        std = np.array(norm_params['std'])
        features = (features - mean) / std
        print_info("Features normalized")
    
    # Predict
    print_section("Predicting Quality Scores")
    if model_type == 'nn':
        predictions = model.predict(features, verbose=0)
    else:
        predictions = model.predict(features)
    
    # Format results
    results = {
        'overall_score': float(predictions[0, 0]),
        'frequency_recovery': float(predictions[0, 1]),
        'mode_shape_match': float(predictions[0, 2]),
        'damping_recovery': float(predictions[0, 3]),
        'interpretation': _interpret_score(predictions[0, 0]),
        'modal_parameters': {
            'original': {
                'frequencies': result['original_modal']['frequencies'],
                'damping': result['original_modal']['damping'],
            },
            'damaged': {
                'frequencies': result['damaged_modal']['frequencies'],
                'damping': result['damaged_modal']['damping'],
            },
            'repaired': {
                'frequencies': result['repaired_modal']['frequencies'],
                'damping': result['repaired_modal']['damping'],
            }
        }
    }
    
    return results


def _interpret_score(score):
    """Interpret overall quality score"""
    if score >= 0.95:
        return "Excellent"
    elif score >= 0.85:
        return "Very Good"
    elif score >= 0.70:
        return "Good"
    elif score >= 0.50:
        return "Fair"
    else:
        return "Poor"


def main():
    """Main prediction pipeline"""
    args = parse_args()
    
    print_header("ML-Based Repair Quality Prediction")
    
    # Load normalization parameters
    norm_params = None
    if args.norm_params:
        norm_params = load_json(args.norm_params)
    else:
        default_path = os.path.join(config.MODELS_DIR, 'normalization_params.json')
        if os.path.exists(default_path):
            norm_params = load_json(default_path)
    
    # Load data
    print_section("Loading Data")
    original = load_csv_data(args.original)
    damaged = load_csv_data(args.damaged)
    repaired = load_csv_data(args.repaired)
    
    # Predict
    results = predict(args.model, args.model_type, original, damaged, repaired, norm_params)
    
    # Display results
    print_section("Prediction Results")
    print_info(f"\n{'Metric':<30} {'Score':>10}")
    print_info("-" * 42)
    print_info(f"{'Overall Quality Score':<30} {results['overall_score']:>10.4f}")
    print_info(f"{'Frequency Recovery':<30} {results['frequency_recovery']:>10.4f}")
    print_info(f"{'Mode Shape Match':<30} {results['mode_shape_match']:>10.4f}")
    print_info(f"{'Damping Recovery':<30} {results['damping_recovery']:>10.4f}")
    print_info("-" * 42)
    print_success(f"\nInterpretation: {results['interpretation']}")
    
    # Save results
    if args.output:
        save_json(results, args.output)
    else:
        output_path = os.path.join(config.OUTPUT_DIR, 'prediction_results.json')
        save_json(results, output_path)


if __name__ == '__main__':
    main()
