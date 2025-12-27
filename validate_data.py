#!/usr/bin/env python3
"""
Data validation script for real accelerometer data
Checks if CSV files are ready for ML training/prediction
"""
import numpy as np
import pandas as pd
import argparse
import os
from typing import Dict, List, Tuple

from utils import print_header, print_section, print_success, print_warning, print_error, print_info


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Validate accelerometer data quality')
    
    parser.add_argument('--original', type=str, required=True,
                       help='Path to original state CSV')
    parser.add_argument('--damaged', type=str, default=None,
                       help='Path to damaged state CSV (optional)')
    parser.add_argument('--repaired', type=str, default=None,
                       help='Path to repaired state CSV (optional)')
    
    parser.add_argument('--sampling-rate', type=float, default=1000.0,
                       help='Expected sampling rate in Hz (default: 1000)')
    parser.add_argument('--min-duration', type=float, default=3.0,
                       help='Minimum duration in seconds (default: 3)')
    parser.add_argument('--min-snr', type=float, default=10.0,
                       help='Minimum signal-to-noise ratio in dB (default: 10)')
    
    return parser.parse_args()


def load_and_validate_csv(filepath: str, fs: float, min_duration: float) -> Tuple[bool, Dict]:
    """
    Load and validate a single CSV file
    
    Returns:
        (is_valid, info_dict)
    """
    print_section(f"Validating: {os.path.basename(filepath)}")
    
    issues = []
    info = {}
    
    # Check file exists
    if not os.path.exists(filepath):
        print_error(f"File not found: {filepath}")
        return False, {'issues': ['File not found']}
    
    try:
        # Load CSV
        df = pd.read_csv(filepath)
        info['shape'] = df.shape
        print_info(f"Loaded: {df.shape[0]} samples × {df.shape[1]} columns")
        
        # Remove time column if present
        time_cols = [col for col in df.columns if 'time' in col.lower()]
        if time_cols:
            df = df.drop(columns=time_cols)
            print_info(f"Removed time column: {time_cols}")
        
        n_samples, n_sensors = df.shape
        info['n_samples'] = n_samples
        info['n_sensors'] = n_sensors
        
        # Check minimum sensors
        if n_sensors < 2:
            issues.append(f"Too few sensors: {n_sensors} (need at least 2)")
            print_warning(f"⚠ Too few sensors: {n_sensors}")
        else:
            print_success(f"Sensors: {n_sensors}")
        
        # Check duration
        duration = n_samples / fs
        info['duration'] = duration
        if duration < min_duration:
            issues.append(f"Duration too short: {duration:.2f}s (need ≥{min_duration}s)")
            print_warning(f"⚠ Duration: {duration:.2f}s (recommended ≥{min_duration}s)")
        else:
            print_success(f"Duration: {duration:.2f}s")
        
        # Check for NaN/inf
        has_nan = df.isna().any().any()
        has_inf = np.isinf(df.values).any()
        
        if has_nan:
            nan_count = df.isna().sum().sum()
            issues.append(f"Contains {nan_count} NaN values")
            print_error(f"✗ Found {nan_count} NaN values")
        else:
            print_success("No NaN values")
        
        if has_inf:
            issues.append("Contains infinite values")
            print_error("✗ Found infinite values")
        else:
            print_success("No infinite values")
        
        # Check data range and statistics
        data_array = df.values
        info['min'] = float(np.min(data_array))
        info['max'] = float(np.max(data_array))
        info['mean'] = float(np.mean(data_array))
        info['std'] = float(np.std(data_array))
        
        print_info(f"Data range: [{info['min']:.4f}, {info['max']:.4f}]")
        print_info(f"Mean: {info['mean']:.4f}, Std: {info['std']:.4f}")
        
        # Check if data is clipped (saturated)
        threshold = 0.95 * max(abs(info['min']), abs(info['max']))
        clipped_count = np.sum(np.abs(data_array) > threshold)
        clipped_percentage = 100 * clipped_count / data_array.size
        
        if clipped_percentage > 1.0:
            issues.append(f"Possible clipping: {clipped_percentage:.1f}% of samples near limits")
            print_warning(f"⚠ Possible clipping: {clipped_percentage:.1f}% samples near limits")
        else:
            print_success(f"No significant clipping")
        
        # Estimate SNR (simplified)
        signal_power = np.var(data_array)
        # Assume high-frequency component is noise
        from scipy import signal as sp_signal
        nyquist = fs / 2
        try:
            sos = sp_signal.butter(4, [0.8 * nyquist, nyquist], btype='band', fs=fs, output='sos')
            noise_estimate = np.zeros_like(data_array)
            for i in range(n_sensors):
                noise_estimate[:, i] = sp_signal.sosfilt(sos, data_array[:, i])
            noise_power = np.var(noise_estimate)
            
            if noise_power > 0:
                snr_db = 10 * np.log10(signal_power / noise_power)
                info['snr_db'] = float(snr_db)
                print_info(f"Estimated SNR: {snr_db:.1f} dB")
                
                if snr_db < 10:
                    issues.append(f"Low SNR: {snr_db:.1f} dB (noisy data)")
                    print_warning(f"⚠ Low SNR: {snr_db:.1f} dB")
                else:
                    print_success(f"Good SNR: {snr_db:.1f} dB")
            else:
                info['snr_db'] = None
                print_info("Could not estimate SNR")
        except Exception as e:
            info['snr_db'] = None
            print_info(f"Could not estimate SNR: {e}")
        
        # Check for constant signals (broken sensors)
        for i, col in enumerate(df.columns):
            col_std = df[col].std()
            if col_std < 1e-6:
                issues.append(f"Sensor {col} appears constant (broken sensor?)")
                print_error(f"✗ Sensor {col} has no variation (std={col_std:.2e})")
        
        info['issues'] = issues
        is_valid = len(issues) == 0
        
        if is_valid:
            print_success(f"✓ {os.path.basename(filepath)} is VALID")
        else:
            print_warning(f"⚠ {os.path.basename(filepath)} has {len(issues)} issue(s)")
        
        return is_valid, info
        
    except Exception as e:
        print_error(f"Failed to load/validate: {e}")
        return False, {'issues': [f'Exception: {str(e)}']}


def compare_consistency(original_info: Dict, damaged_info: Dict = None, repaired_info: Dict = None):
    """Check consistency across three states"""
    print_section("Consistency Check Across States")
    
    states = {'original': original_info}
    if damaged_info:
        states['damaged'] = damaged_info
    if repaired_info:
        states['repaired'] = repaired_info
    
    # Check number of sensors
    sensor_counts = {name: info.get('n_sensors', 0) for name, info in states.items()}
    if len(set(sensor_counts.values())) > 1:
        print_error(f"✗ Inconsistent sensor counts: {sensor_counts}")
        print_error("  All states must have the same number of sensors!")
        return False
    else:
        print_success(f"✓ Consistent sensor count: {list(sensor_counts.values())[0]}")
    
    # Check durations are similar (within 20%)
    durations = {name: info.get('duration', 0) for name, info in states.items()}
    duration_values = list(durations.values())
    if len(duration_values) > 1:
        max_dur = max(duration_values)
        min_dur = min(duration_values)
        if max_dur > 0 and (max_dur - min_dur) / max_dur > 0.2:
            print_warning(f"⚠ Duration varies significantly: {durations}")
            print_warning("  Recommended: Keep durations within 20% of each other")
        else:
            print_success(f"✓ Consistent durations: {durations}")
    
    # Check amplitudes (damaged should be different from original)
    if 'original' in states and 'damaged' in states:
        orig_std = original_info.get('std', 0)
        dmg_std = damaged_info.get('std', 0)
        
        if orig_std > 0:
            change_pct = abs(dmg_std - orig_std) / orig_std * 100
            if change_pct < 5:
                print_warning(f"⚠ Damaged state very similar to original ({change_pct:.1f}% change)")
                print_warning("  Check if damage was significant enough")
            else:
                print_success(f"✓ Damaged state differs from original ({change_pct:.1f}% change)")
    
    return True


def main():
    """Main validation pipeline"""
    args = parse_args()
    
    print_header("Accelerometer Data Validation")
    print_info(f"Sampling Rate: {args.sampling_rate} Hz")
    print_info(f"Minimum Duration: {args.min_duration} s")
    print_info(f"Minimum SNR: {args.min_snr} dB")
    
    # Validate original state
    original_valid, original_info = load_and_validate_csv(
        args.original, args.sampling_rate, args.min_duration
    )
    
    # Validate damaged state if provided
    damaged_valid, damaged_info = True, None
    if args.damaged:
        damaged_valid, damaged_info = load_and_validate_csv(
            args.damaged, args.sampling_rate, args.min_duration
        )
    
    # Validate repaired state if provided
    repaired_valid, repaired_info = True, None
    if args.repaired:
        repaired_valid, repaired_info = load_and_validate_csv(
            args.repaired, args.sampling_rate, args.min_duration
        )
    
    # Check consistency across states
    if args.damaged or args.repaired:
        compare_consistency(original_info, damaged_info, repaired_info)
    
    # Final summary
    print_header("Validation Summary")
    
    all_valid = original_valid and damaged_valid and repaired_valid
    
    if all_valid:
        print_success("✓ ALL FILES ARE VALID AND READY FOR ML!")
        print_info("\nNext steps:")
        print_info("  1. cd ml123")
        print_info("  2. ./run_ml.sh train  (if training)")
        print_info("  3. ./run_ml.sh predict models/nn_*.h5  (if predicting)")
        return 0
    else:
        print_warning("⚠ SOME FILES HAVE ISSUES")
        print_info("\nPlease fix the issues above before proceeding.")
        print_info("Common fixes:")
        print_info("  • Remove NaN/inf values")
        print_info("  • Record longer duration (5-10 seconds)")
        print_info("  • Check sensor connections (constant signals)")
        print_info("  • Ensure consistent sensor count across states")
        return 1


if __name__ == '__main__':
    exit(main())
