"""
Utility functions for ML repair analyzer
"""
import numpy as np
import pandas as pd
import sys
import os
from typing import Tuple, List, Dict, Any
import json
from datetime import datetime

try:
    from colorama import Fore, Style, init as colorama_init
    colorama_init(autoreset=True)
except ImportError:
    class _Dummy:
        RESET_ALL = ""
        BRIGHT = ""
    class _Fore(_Dummy):
        GREEN = ""
        YELLOW = ""
        RED = ""
        CYAN = ""
        MAGENTA = ""
    Fore = _Fore()
    Style = _Dummy()


def print_header(text: str, color=Fore.CYAN):
    """Print a formatted header"""
    border = "=" * 80
    print(f"\n{color}{Style.BRIGHT}{border}")
    print(f"{text:^80}")
    print(f"{border}{Style.RESET_ALL}\n")


def print_section(text: str, color=Fore.YELLOW):
    """Print a section header"""
    print(f"\n{color}{Style.BRIGHT}{'─' * 80}")
    print(f"  {text}")
    print(f"{'─' * 80}{Style.RESET_ALL}")


def print_success(text: str):
    """Print success message"""
    print(f"{Fore.GREEN}✓ {text}{Style.RESET_ALL}")


def print_warning(text: str):
    """Print warning message"""
    print(f"{Fore.YELLOW}⚠ {text}{Style.RESET_ALL}")


def print_error(text: str):
    """Print error message"""
    print(f"{Fore.RED}✗ {text}{Style.RESET_ALL}")


def print_info(text: str):
    """Print info message"""
    print(f"{Fore.CYAN}ℹ {text}{Style.RESET_ALL}")


def load_csv_data(filepath: str) -> np.ndarray:
    """
    Load sensor data from CSV file
    
    Args:
        filepath: Path to CSV file
        
    Returns:
        numpy array of shape (n_samples, n_sensors)
    """
    try:
        df = pd.read_csv(filepath)
        
        # Remove time column if present
        if 'time' in df.columns.str.lower():
            df = df.drop(columns=[col for col in df.columns if 'time' in col.lower()])
        
        data = df.values
        print_info(f"Loaded {filepath}: {data.shape[0]} samples, {data.shape[1]} sensors")
        return data
    
    except Exception as e:
        print_error(f"Failed to load {filepath}: {e}")
        raise


def save_json(data: Dict[str, Any], filepath: str):
    """Save dictionary to JSON file"""
    try:
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        print_success(f"Saved JSON to {filepath}")
    except Exception as e:
        print_error(f"Failed to save JSON: {e}")
        raise


def load_json(filepath: str) -> Dict[str, Any]:
    """Load JSON file"""
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        print_info(f"Loaded JSON from {filepath}")
        return data
    except Exception as e:
        print_error(f"Failed to load JSON: {e}")
        raise


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Error"""
    return np.mean(np.abs(y_true - y_pred))


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Root Mean Squared Error"""
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate R² score"""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


def print_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str = ""):
    """Print regression metrics"""
    mae = calculate_mae(y_true, y_pred)
    rmse = calculate_rmse(y_true, y_pred)
    r2 = calculate_r2(y_true, y_pred)
    
    print(f"\n{prefix}Metrics:")
    print(f"  MAE:  {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  R²:   {r2:.4f}")
    
    return {'mae': mae, 'rmse': rmse, 'r2': r2}


def normalize_features(X: np.ndarray, mean=None, std=None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize features using z-score normalization
    
    Args:
        X: Feature matrix
        mean: Pre-computed mean (optional)
        std: Pre-computed std (optional)
        
    Returns:
        Normalized X, mean, std
    """
    if mean is None:
        mean = np.mean(X, axis=0)
    if std is None:
        std = np.std(X, axis=0)
        std[std == 0] = 1.0  # Avoid division by zero
    
    X_normalized = (X - mean) / std
    return X_normalized, mean, std


def get_timestamp() -> str:
    """Get current timestamp string"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def ensure_dir(directory: str):
    """Create directory if it doesn't exist"""
    os.makedirs(directory, exist_ok=True)


def clamp(value: float, min_val: float = 0.0, max_val: float = 1.0) -> float:
    """Clamp value between min and max"""
    return max(min_val, min(max_val, value))
