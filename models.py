"""
Machine Learning models for repair quality prediction
Includes: Neural Network, Random Forest, XGBoost
"""
import numpy as np
from typing import Dict, Any, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import xgboost as xgb

# Deep Learning
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("TensorFlow not available, neural network models disabled")

from utils import print_info, print_section, print_success, print_warning
import config


class HybridNeuralNetwork:
    """Neural Network for repair quality prediction"""
    
    def __init__(self, input_dim: int, output_dim: int = 4):
        """
        Args:
            input_dim: Number of input features
            output_dim: Number of outputs (overall, freq, shape, damping scores)
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for Neural Network")
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.model = None
        self.history = None
        self._build_model()
    
    def _build_model(self):
        """Build neural network architecture"""
        nn_config = config.NN_CONFIG
        
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,))
        x = inputs
        
        # Batch normalization
        x = layers.BatchNormalization()(x)
        
        # Hidden layers
        for units in nn_config['hidden_layers']:
            x = layers.Dense(units, activation=nn_config['activation'])(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(nn_config['dropout_rate'])(x)
        
        # Output layer
        outputs = layers.Dense(self.output_dim, activation=nn_config['output_activation'])(x)
        
        # Clip outputs to [0, 1] range
        outputs = tf.clip_by_value(outputs, 0.0, 1.0)
        
        # Build model
        self.model = keras.Model(inputs=inputs, outputs=outputs)
        
        # Compile
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=nn_config['learning_rate']),
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        print_info(f"Built Neural Network: {self.input_dim} inputs → {nn_config['hidden_layers']} → {self.output_dim} outputs")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Train the neural network
        
        Args:
            X_train: Training features
            y_train: Training labels (n_samples, 4) - [overall, freq, shape, damping]
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Training history
        """
        print_section("Training Neural Network")
        
        nn_config = config.NN_CONFIG
        
        # Callbacks
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=nn_config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=10,
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Validation data
        validation_data = (X_val, y_val) if X_val is not None else None
        
        # Train
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            epochs=nn_config['epochs'],
            batch_size=nn_config['batch_size'],
            callbacks=callback_list,
            verbose=1
        )
        
        print_success("Neural Network training completed")
        
        return self.history.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict repair quality scores"""
        return self.model.predict(X, verbose=0)
    
    def save(self, filepath: str):
        """Save model to file"""
        self.model.save(filepath)
        print_success(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        print_success(f"Model loaded from {filepath}")


class RandomForestModel:
    """Random Forest for repair quality prediction"""
    
    def __init__(self, output_dim: int = 4):
        """
        Args:
            output_dim: Number of outputs (multi-output regression)
        """
        self.output_dim = output_dim
        self.models = []  # One model per output
        self._build_models()
    
    def _build_models(self):
        """Build random forest models"""
        rf_config = config.RF_CONFIG
        
        for i in range(self.output_dim):
            model = RandomForestRegressor(
                n_estimators=rf_config['n_estimators'],
                max_depth=rf_config['max_depth'],
                min_samples_split=rf_config['min_samples_split'],
                min_samples_leaf=rf_config['min_samples_leaf'],
                random_state=rf_config['random_state'] + i,
                n_jobs=-1
            )
            self.models.append(model)
        
        print_info(f"Built {self.output_dim} Random Forest models")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """
        Train random forest models
        
        Args:
            X_train: Training features
            y_train: Training labels (n_samples, output_dim)
            
        Returns:
            Training info
        """
        print_section("Training Random Forest")
        
        results = {}
        
        for i, model in enumerate(self.models):
            print_info(f"Training output {i+1}/{self.output_dim}...")
            model.fit(X_train, y_train[:, i])
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train[:, i], 
                                       cv=5, scoring='r2', n_jobs=-1)
            results[f'output_{i}_cv_r2'] = cv_scores.mean()
            print_info(f"  CV R² = {cv_scores.mean():.4f}")
        
        print_success("Random Forest training completed")
        
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict repair quality scores"""
        predictions = np.zeros((X.shape[0], self.output_dim))
        for i, model in enumerate(self.models):
            predictions[:, i] = model.predict(X)
        return np.clip(predictions, 0, 1)
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> Dict[int, np.ndarray]:
        """Get feature importance for each output"""
        importance = {}
        for i, model in enumerate(self.models):
            importance[i] = model.feature_importances_
        return importance


class XGBoostModel:
    """XGBoost for repair quality prediction"""
    
    def __init__(self, output_dim: int = 4):
        """
        Args:
            output_dim: Number of outputs
        """
        self.output_dim = output_dim
        self.models = []
        self._build_models()
    
    def _build_models(self):
        """Build XGBoost models"""
        xgb_config = config.XGB_CONFIG
        
        for i in range(self.output_dim):
            model = xgb.XGBRegressor(
                n_estimators=xgb_config['n_estimators'],
                max_depth=xgb_config['max_depth'],
                learning_rate=xgb_config['learning_rate'],
                subsample=xgb_config['subsample'],
                colsample_bytree=xgb_config['colsample_bytree'],
                random_state=xgb_config['random_state'] + i,
                n_jobs=-1
            )
            self.models.append(model)
        
        print_info(f"Built {self.output_dim} XGBoost models")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """
        Train XGBoost models
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Training info
        """
        print_section("Training XGBoost")
        
        results = {}
        
        for i, model in enumerate(self.models):
            print_info(f"Training output {i+1}/{self.output_dim}...")
            
            eval_set = [(X_train, y_train[:, i])]
            if X_val is not None:
                eval_set.append((X_val, y_val[:, i]))
            
            model.fit(
                X_train, y_train[:, i],
                eval_set=eval_set,
                verbose=False
            )
            
            # Get best score
            results[f'output_{i}_best_score'] = model.best_score
            print_info(f"  Best score = {model.best_score:.4f}")
        
        print_success("XGBoost training completed")
        
        return results
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict repair quality scores"""
        predictions = np.zeros((X.shape[0], self.output_dim))
        for i, model in enumerate(self.models):
            predictions[:, i] = model.predict(X)
        return np.clip(predictions, 0, 1)
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> Dict[int, np.ndarray]:
        """Get feature importance for each output"""
        importance = {}
        for i, model in enumerate(self.models):
            importance[i] = model.feature_importances_
        return importance


def create_model(model_type: str, input_dim: int, output_dim: int = 4):
    """
    Factory function to create models
    
    Args:
        model_type: 'nn', 'rf', or 'xgb'
        input_dim: Number of input features
        output_dim: Number of outputs
        
    Returns:
        Model instance
    """
    if model_type == 'nn':
        return HybridNeuralNetwork(input_dim, output_dim)
    elif model_type == 'rf':
        return RandomForestModel(output_dim)
    elif model_type == 'xgb':
        return XGBoostModel(output_dim)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
