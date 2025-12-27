"""
Feature extraction from sensor data using physics-based modal analysis
Extracts modal features that will be used for ML training
"""
import numpy as np
from scipy.signal import find_peaks, hilbert, butter, sosfiltfilt, savgol_filter
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from utils import print_info, print_section, print_warning
import config


class FeatureExtractor:
    """Extract modal features from vibration data"""
    
    def __init__(self, fs: float = None, min_freq: float = None, max_freq: float = None, max_modes: int = None):
        self.fs = fs or config.SAMPLING_RATE
        self.min_freq = min_freq or config.MIN_FREQ
        self.max_freq = max_freq or config.MAX_FREQ
        self.max_modes = max_modes or config.MAX_MODES
        
    def extract_features_from_states(self, 
                                     original: np.ndarray,
                                     damaged: np.ndarray,
                                     repaired: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract all features from three structural states
        
        Args:
            original: Original state sensor data (n_samples, n_sensors)
            damaged: Damaged state sensor data
            repaired: Repaired state sensor data
            
        Returns:
            Dictionary containing feature vectors and labels
        """
        print_section("Extracting Modal Features")
        
        # Extract modal parameters for each state
        print_info("Analyzing Original state...")
        original_modal = self._extract_modal_parameters(original)
        
        print_info("Analyzing Damaged state...")
        damaged_modal = self._extract_modal_parameters(damaged)
        
        print_info("Analyzing Repaired state...")
        repaired_modal = self._extract_modal_parameters(repaired)
        
        # Match modes between states
        print_info("Matching modes between states...")
        matched_indices = self._match_modes(original_modal, damaged_modal, repaired_modal)
        
        # Compute quality metrics (ground truth labels)
        print_info("Computing quality metrics...")
        quality_scores = self._compute_quality_metrics(
            original_modal, damaged_modal, repaired_modal, matched_indices
        )
        
        # Build feature vectors
        print_info("Building feature vectors...")
        features = self._build_feature_vectors(
            original_modal, damaged_modal, repaired_modal, matched_indices
        )
        
        return {
            'features': features,
            'labels': quality_scores,
            'original_modal': original_modal,
            'damaged_modal': damaged_modal,
            'repaired_modal': repaired_modal,
        }
    
    def _extract_modal_parameters(self, data: np.ndarray) -> Dict:
        """Extract modal parameters from sensor data"""
        n_samples, n_sensors = data.shape
        
        # Compute average response
        avg_response = np.mean(data, axis=1)
        
        # FFT analysis
        window = np.hanning(n_samples)
        fft_result = np.fft.rfft(avg_response * window)
        frequencies = np.fft.rfftfreq(n_samples, 1/self.fs)
        amplitude = np.abs(fft_result)
        amplitude = amplitude / np.max(amplitude)  # Normalize
        
        # Find peaks (natural frequencies)
        freq_mask = (frequencies >= self.min_freq) & (frequencies <= self.max_freq)
        amplitude_masked = amplitude.copy()
        amplitude_masked[~freq_mask] = 0
        
        # Smooth for peak detection
        if len(amplitude_masked) > 11:
            amplitude_smooth = savgol_filter(amplitude_masked, 11, 3)
        else:
            amplitude_smooth = amplitude_masked
        
        min_distance_bins = int(config.MIN_PEAK_DISTANCE_HZ * n_samples / self.fs)
        peaks, properties = find_peaks(
            amplitude_smooth,
            height=config.MIN_PEAK_REL_HEIGHT,
            distance=max(1, min_distance_bins),
            prominence=0.05
        )
        
        # Filter peaks by frequency range
        valid_peaks = peaks[(frequencies[peaks] >= self.min_freq) & 
                           (frequencies[peaks] <= self.max_freq)]
        
        # Sort by amplitude and take top modes
        if len(valid_peaks) > 0:
            peak_amplitudes = amplitude[valid_peaks]
            sorted_indices = np.argsort(peak_amplitudes)[::-1]
            valid_peaks = valid_peaks[sorted_indices[:self.max_modes]]
            valid_peaks = valid_peaks[np.argsort(frequencies[valid_peaks])]
        
        natural_frequencies = frequencies[valid_peaks].tolist()
        
        # Extract mode shapes
        mode_shapes = []
        for peak_idx in valid_peaks:
            mode_shape = []
            for sensor_idx in range(n_sensors):
                sensor_fft = np.fft.rfft(data[:, sensor_idx] * window)
                mode_amplitude = np.abs(sensor_fft[peak_idx])
                mode_shape.append(mode_amplitude)
            
            # Normalize mode shape
            mode_shape = np.array(mode_shape)
            if np.max(mode_shape) > 0:
                mode_shape = mode_shape / np.max(mode_shape)
            mode_shapes.append(mode_shape.tolist())
        
        # Estimate damping (simplified)
        damping_ratios = self._estimate_damping_simple(data, natural_frequencies)
        
        return {
            'frequencies': natural_frequencies,
            'mode_shapes': mode_shapes,
            'damping': damping_ratios,
            'fft_frequencies': frequencies,
            'fft_amplitude': amplitude,
        }
    
    def _estimate_damping_simple(self, data: np.ndarray, frequencies: List[float]) -> List[float]:
        """Simplified damping estimation"""
        damping_ratios = []
        avg_response = np.mean(data, axis=1)
        
        for freq in frequencies:
            try:
                # Bandpass filter around frequency
                bandwidth = max(2.0, 0.05 * freq)
                sos = butter(4, [freq - bandwidth, freq + bandwidth], 
                           btype='band', fs=self.fs, output='sos')
                filtered = sosfiltfilt(sos, avg_response)
                
                # Hilbert envelope
                analytic = hilbert(filtered)
                envelope = np.abs(analytic)
                envelope = np.maximum(envelope, 1e-10)
                
                # Fit exponential decay
                time = np.arange(len(envelope)) / self.fs
                log_env = np.log(envelope)
                
                # Use middle 80% of signal
                start_idx = int(0.1 * len(log_env))
                end_idx = int(0.9 * len(log_env))
                
                if end_idx > start_idx + 10:
                    coeffs = np.polyfit(time[start_idx:end_idx], 
                                       log_env[start_idx:end_idx], 1)
                    damping = -coeffs[0] / (2 * np.pi * freq)
                    damping = np.clip(damping, 0.001, config.MAX_DAMPING)
                else:
                    damping = 0.05  # Default
                    
            except Exception:
                damping = 0.05  # Default if estimation fails
            
            damping_ratios.append(damping)
        
        return damping_ratios
    
    def _match_modes(self, original: Dict, damaged: Dict, repaired: Dict) -> Dict:
        """Match modes between different states using frequency and MAC"""
        
        def compute_mac(shape1: np.ndarray, shape2: np.ndarray) -> float:
            """Modal Assurance Criterion"""
            if len(shape1) != len(shape2):
                return 0.0
            numerator = np.abs(np.dot(shape1, shape2)) ** 2
            denominator = np.dot(shape1, shape1) * np.dot(shape2, shape2)
            return numerator / denominator if denominator > 0 else 0.0
        
        n_orig = len(original['frequencies'])
        n_rep = len(repaired['frequencies'])
        
        if n_orig == 0 or n_rep == 0:
            return {'original_to_repaired': [], 'matched_count': 0}
        
        # Build cost matrix
        cost_matrix = np.zeros((n_orig, n_rep))
        for i in range(n_orig):
            for j in range(n_rep):
                # Frequency difference cost
                freq_diff = abs(original['frequencies'][i] - repaired['frequencies'][j])
                freq_norm = freq_diff / max(15.0, 0.15 * original['frequencies'][i])
                
                # MAC cost (1 - MAC)
                mac = 0.0
                if i < len(original['mode_shapes']) and j < len(repaired['mode_shapes']):
                    mac = compute_mac(
                        np.array(original['mode_shapes'][i]),
                        np.array(repaired['mode_shapes'][j])
                    )
                
                # Combined cost
                cost_matrix[i, j] = 0.6 * freq_norm + 0.4 * (1 - mac)
        
        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matching = []
        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] < 1.0:  # Only accept reasonable matches
                matching.append((i, j))
        
        return {
            'original_to_repaired': matching,
            'matched_count': len(matching)
        }
    
    def _compute_quality_metrics(self, original: Dict, damaged: Dict, 
                                 repaired: Dict, matched_indices: Dict) -> Dict:
        """Compute quality scores (ground truth labels for ML)"""
        
        matches = matched_indices['original_to_repaired']
        if len(matches) == 0:
            return {
                'overall_score': 0.0,
                'frequency_recovery': 0.0,
                'mode_shape_match': 0.0,
                'damping_recovery': 0.0,
            }
        
        freq_recoveries = []
        shape_macs = []
        damp_recoveries = []
        
        for orig_idx, rep_idx in matches:
            # Frequency recovery
            f_orig = original['frequencies'][orig_idx]
            f_dmg = damaged['frequencies'][orig_idx] if orig_idx < len(damaged['frequencies']) else f_orig
            f_rep = repaired['frequencies'][rep_idx]
            
            if abs(f_orig - f_dmg) > 0.1:
                freq_rec = np.clip((f_rep - f_dmg) / (f_orig - f_dmg), 0, 1)
            else:
                freq_rec = 1.0
            freq_recoveries.append(freq_rec)
            
            # Mode shape MAC
            if orig_idx < len(original['mode_shapes']) and rep_idx < len(repaired['mode_shapes']):
                shape1 = np.array(original['mode_shapes'][orig_idx])
                shape2 = np.array(repaired['mode_shapes'][rep_idx])
                mac = np.abs(np.dot(shape1, shape2)) ** 2 / (np.dot(shape1, shape1) * np.dot(shape2, shape2))
                shape_macs.append(mac)
            
            # Damping recovery
            d_orig = original['damping'][orig_idx]
            d_dmg = damaged['damping'][orig_idx] if orig_idx < len(damaged['damping']) else d_orig
            d_rep = repaired['damping'][rep_idx]
            
            if abs(d_orig - d_dmg) > 0.001:
                damp_rec = np.clip(1 - abs(d_rep - d_orig) / abs(d_dmg - d_orig), 0, 1)
            else:
                damp_rec = 1.0
            damp_recoveries.append(damp_rec)
        
        # Average metrics
        freq_score = np.mean(freq_recoveries) if freq_recoveries else 0.0
        shape_score = np.mean(shape_macs) if shape_macs else 0.0
        damp_score = np.mean(damp_recoveries) if damp_recoveries else 0.0
        
        overall = (config.QUALITY_WEIGHTS['frequency_recovery'] * freq_score +
                  config.QUALITY_WEIGHTS['mode_shape_match'] * shape_score +
                  config.QUALITY_WEIGHTS['damping_recovery'] * damp_score)
        
        return {
            'overall_score': overall,
            'frequency_recovery': freq_score,
            'mode_shape_match': shape_score,
            'damping_recovery': damp_score,
        }
    
    def _build_feature_vectors(self, original: Dict, damaged: Dict, 
                               repaired: Dict, matched_indices: Dict) -> np.ndarray:
        """Build feature vectors for ML from modal parameters"""
        
        features = []
        
        # Frequency features
        if config.FEATURE_GROUPS['frequencies']:
            features.extend(original['frequencies'][:self.max_modes] + [0] * (self.max_modes - len(original['frequencies'])))
            features.extend(damaged['frequencies'][:self.max_modes] + [0] * (self.max_modes - len(damaged['frequencies'])))
            features.extend(repaired['frequencies'][:self.max_modes] + [0] * (self.max_modes - len(repaired['frequencies'])))
        
        # Frequency shifts
        if config.FEATURE_GROUPS['frequency_shifts']:
            for i in range(self.max_modes):
                if i < len(original['frequencies']) and i < len(repaired['frequencies']):
                    features.append(repaired['frequencies'][i] - original['frequencies'][i])
                    if i < len(damaged['frequencies']):
                        features.append(damaged['frequencies'][i] - original['frequencies'][i])
                    else:
                        features.append(0)
                else:
                    features.extend([0, 0])
        
        # Mode shapes (flattened)
        if config.FEATURE_GROUPS['mode_shapes']:
            for mode_shapes in [original['mode_shapes'], repaired['mode_shapes']]:
                for i in range(self.max_modes):
                    if i < len(mode_shapes):
                        features.extend(mode_shapes[i])
                    else:
                        features.extend([0] * 4)  # Assume 4 sensors
        
        # Damping ratios
        if config.FEATURE_GROUPS['damping']:
            features.extend(original['damping'][:self.max_modes] + [0] * (self.max_modes - len(original['damping'])))
            features.extend(damaged['damping'][:self.max_modes] + [0] * (self.max_modes - len(damaged['damping'])))
            features.extend(repaired['damping'][:self.max_modes] + [0] * (self.max_modes - len(repaired['damping'])))
        
        # Spectral statistics
        if config.FEATURE_GROUPS['spectral_features']:
            for modal in [original, repaired]:
                amp = modal['fft_amplitude']
                features.extend([
                    np.mean(amp),
                    np.std(amp),
                    np.max(amp),
                    np.sum(amp),
                ])
        
        return np.array(features)
