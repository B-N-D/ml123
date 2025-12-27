"""
Data augmentation for structural vibration data
Generates synthetic samples to overcome limited training data
"""
import numpy as np
from typing import Tuple, List
import warnings
warnings.filterwarnings('ignore')

from utils import print_info, print_section, print_success
import config


class DataAugmenter:
    """Generate augmented vibration data"""
    
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        
    def augment_dataset(self, 
                       original: np.ndarray,
                       damaged: np.ndarray,
                       repaired: np.ndarray,
                       n_samples: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """
        Generate augmented dataset
        
        Args:
            original: Original state data
            damaged: Damaged state data
            repaired: Repaired state data
            n_samples: Number of augmented samples to generate
            
        Returns:
            List of (original, damaged, repaired) tuples
        """
        print_section("Augmenting Dataset")
        print_info(f"Generating {n_samples} synthetic samples...")
        
        augmented_data = []
        
        # Always include original data
        augmented_data.append((original.copy(), damaged.copy(), repaired.copy()))
        
        # Generate synthetic samples
        for i in range(n_samples - 1):
            # Random augmentation parameters
            noise_level = self.rng.choice(config.AUGMENTATION_CONFIGS['noise_level'])
            amp_scale = self.rng.choice(config.AUGMENTATION_CONFIGS['amplitude_scale'])
            time_warp = self.rng.choice(config.AUGMENTATION_CONFIGS['time_warp'])
            
            # Apply augmentations
            orig_aug = self._augment_signal(original, noise_level, amp_scale, time_warp)
            dmg_aug = self._augment_signal(damaged, noise_level, amp_scale, time_warp)
            rep_aug = self._augment_signal(repaired, noise_level, amp_scale, time_warp)
            
            augmented_data.append((orig_aug, dmg_aug, rep_aug))
            
            if (i + 1) % 100 == 0:
                print_info(f"  Generated {i + 1}/{n_samples - 1} samples")
        
        print_success(f"Generated {len(augmented_data)} total samples (1 original + {n_samples-1} synthetic)")
        
        return augmented_data
    
    def _augment_signal(self, data: np.ndarray, noise_level: float, 
                       amp_scale: float, time_warp: float) -> np.ndarray:
        """
        Apply augmentation transformations to signal
        
        Args:
            data: Input signal (n_samples, n_sensors)
            noise_level: Gaussian noise level (relative to signal std)
            amp_scale: Amplitude scaling factor
            time_warp: Time axis warping factor
            
        Returns:
            Augmented signal
        """
        augmented = data.copy()
        
        # 1. Add Gaussian noise
        if noise_level > 0:
            noise = self.rng.randn(*augmented.shape) * noise_level * np.std(augmented, axis=0)
            augmented = augmented + noise
        
        # 2. Scale amplitude
        if amp_scale != 1.0:
            augmented = augmented * amp_scale
        
        # 3. Time warping (resample)
        if time_warp != 1.0:
            n_samples_orig = augmented.shape[0]
            n_samples_new = int(n_samples_orig * time_warp)
            
            if n_samples_new > 10:  # Safety check
                indices = np.linspace(0, n_samples_orig - 1, n_samples_new)
                augmented_warped = np.zeros((n_samples_new, augmented.shape[1]))
                
                for sensor_idx in range(augmented.shape[1]):
                    augmented_warped[:, sensor_idx] = np.interp(
                        indices, 
                        np.arange(n_samples_orig),
                        augmented[:, sensor_idx]
                    )
                
                # Resample back to original length
                indices_back = np.linspace(0, n_samples_new - 1, n_samples_orig)
                augmented = np.zeros_like(data)
                for sensor_idx in range(augmented.shape[1]):
                    augmented[:, sensor_idx] = np.interp(
                        indices_back,
                        np.arange(n_samples_new),
                        augmented_warped[:, sensor_idx]
                    )
        
        # 4. Random sensor dropout (occasionally)
        if self.rng.rand() < 0.1:  # 10% chance
            dropout_sensor = self.rng.randint(augmented.shape[1])
            augmented[:, dropout_sensor] *= 0.5  # Reduce signal, not zero to maintain structure
        
        # 5. Add low-frequency drift (occasionally)
        if self.rng.rand() < 0.15:  # 15% chance
            drift_freq = self.rng.uniform(0.1, 1.0)  # Hz
            t = np.linspace(0, augmented.shape[0] / config.SAMPLING_RATE, augmented.shape[0])
            drift = 0.1 * np.sin(2 * np.pi * drift_freq * t)[:, np.newaxis]
            augmented = augmented + drift * np.std(augmented, axis=0)
        
        return augmented
    
    def augment_features(self, features: np.ndarray, labels: np.ndarray,
                        n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Augment feature vectors directly (alternative to signal augmentation)
        
        Args:
            features: Feature vectors (n_samples, n_features)
            labels: Target labels (n_samples, n_targets)
            n_samples: Number of augmented samples to generate
            
        Returns:
            Augmented features and labels
        """
        print_section("Augmenting Features")
        print_info(f"Generating {n_samples} synthetic feature samples...")
        
        augmented_features = [features.copy()]
        augmented_labels = [labels.copy()]
        
        for i in range(n_samples - 1):
            # Add small perturbations to features
            noise = self.rng.randn(*features.shape) * 0.05 * np.std(features, axis=0)
            feat_aug = features + noise
            
            # Slightly perturb labels (quality scores)
            label_noise = self.rng.randn(*labels.shape) * 0.02
            label_aug = np.clip(labels + label_noise, 0, 1)
            
            augmented_features.append(feat_aug)
            augmented_labels.append(label_aug)
            
            if (i + 1) % 100 == 0:
                print_info(f"  Generated {i + 1}/{n_samples - 1} samples")
        
        features_final = np.vstack(augmented_features)
        labels_final = np.vstack(augmented_labels)
        
        print_success(f"Generated {features_final.shape[0]} total feature samples")
        
        return features_final, labels_final
