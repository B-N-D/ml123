# ML-Based Structural Repair Quality Analyzer

## Approach: Hybrid Feature Engineering + Neural Networks

### Why This Approach?
1. **Limited Data Problem**: Only 3 CSV files → Solution: Data augmentation
2. **Physics-Informed ML**: Extract modal features (frequencies, damping, mode shapes)
3. **Neural Network**: Learn complex patterns in feature space
4. **Comparison**: Benchmark against traditional signal processing

### Architecture
```
Raw Sensor Data → Feature Extraction → Data Augmentation → Neural Network → Quality Prediction
                  (Physics-based)     (Synthetic samples)   (Deep Learning)
```

### Models Included
1. **Feature-Based Neural Network** (Primary - RECOMMENDED)
   - Input: Modal features (frequencies, damping ratios, mode shapes)
   - Architecture: Dense layers with dropout
   - Output: Repair quality scores

2. **Random Forest** (Baseline)
   - Interpretable, works well with small data
   - Feature importance analysis

3. **XGBoost** (Performance)
   - State-of-art gradient boosting
   - Best for tabular data

### Data Augmentation Strategy
- Noise injection (Gaussian, sensor noise)
- Frequency shifts (simulate different structures)
- Amplitude scaling (different excitation levels)
- Time warping (simulate sampling rate variations)
- **Result**: 3 samples → 1000+ training samples

### Project Structure
```
ml123/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── config.py                 # Configuration
├── feature_extractor.py      # Extract modal features from CSVs
├── data_augmentation.py      # Generate synthetic training data
├── models.py                 # ML model architectures
├── train.py                  # Training pipeline
├── evaluate.py               # Model evaluation
├── predict.py                # Inference on new data
├── compare.py                # Compare ML vs Traditional
└── utils.py                  # Helper functions
```

## Quick Start
```bash
# Install dependencies
pip install -r requirements.txt

# Train models (with data augmentation)
python train.py --augment --n-samples 1000

# Evaluate performance
python evaluate.py --model hybrid_nn

# Compare with traditional approach
python compare.py
```

## Team: HEXAGON (ML Edition)
Structural repair quality analysis using machine learning
