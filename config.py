"""
Configuration for ML-based repair quality analyzer
"""
import os

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, '..', 'python123', 'sample_data')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')

# Signal Processing Parameters (inherited from physics-based approach)
SAMPLING_RATE = 1000.0  # Hz
MIN_FREQ = 5.0  # Hz
MAX_FREQ = 400.0  # Hz
MAX_MODES = 5
MIN_PEAK_REL_HEIGHT = 0.10
MIN_PEAK_DISTANCE_HZ = 4.0

# Data Augmentation Parameters
AUGMENTATION_CONFIGS = {
    'noise_level': [0.01, 0.02, 0.05, 0.1],  # Relative noise levels
    'freq_shift': [-2, -1, 0, 1, 2],  # Hz to shift frequencies
    'amplitude_scale': [0.8, 0.9, 1.0, 1.1, 1.2],  # Scaling factors
    'time_warp': [0.95, 0.98, 1.0, 1.02, 1.05],  # Time axis scaling
}
N_AUGMENTED_SAMPLES = 1000  # Total synthetic samples to generate

# Neural Network Architecture
NN_CONFIG = {
    'hidden_layers': [128, 64, 32],
    'dropout_rate': 0.3,
    'activation': 'relu',
    'output_activation': 'linear',
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 200,
    'validation_split': 0.2,
    'early_stopping_patience': 20,
}

# Random Forest Configuration
RF_CONFIG = {
    'n_estimators': 200,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'random_state': 42,
}

# XGBoost Configuration
XGB_CONFIG = {
    'n_estimators': 200,
    'max_depth': 6,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42,
}

# Feature Engineering
FEATURE_GROUPS = {
    'frequencies': True,  # Natural frequencies
    'frequency_shifts': True,  # Δf between states
    'mode_shapes': True,  # Mode shape vectors
    'mac_values': True,  # Modal Assurance Criterion
    'damping': True,  # Damping ratios
    'spectral_features': True,  # FFT-based features
}

# Training Configuration
TRAIN_CONFIG = {
    'test_split': 0.2,
    'random_state': 42,
    'cv_folds': 5,  # Cross-validation folds
}

# Quality Score Weights (inherited from traditional approach)
QUALITY_WEIGHTS = {
    'frequency_recovery': 0.5,
    'mode_shape_match': 0.3,
    'damping_recovery': 0.2,
}

# Logging
VERBOSE = True
LOG_FILE = os.path.join(OUTPUT_DIR, 'training.log')

# Create directories if they don't exist
for directory in [OUTPUT_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)
