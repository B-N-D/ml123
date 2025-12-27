# 🚀 Quick Start Guide

## Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
cd ml123
pip install -r requirements.txt
```

### Step 2: Train ML Models
```bash
# Train all models with data augmentation (recommended)
./run_ml.sh train

# OR quick test without augmentation
./run_ml.sh train-fast
```

### Step 3: Compare Results
```bash
# Compare ML vs Traditional approach
./run_ml.sh compare models/nn_model_*.h5
```

---

## 📚 Complete Usage Examples

### Training

```bash
# Train all models (Neural Network, Random Forest, XGBoost)
./run_ml.sh train

# Train specific model only
./run_ml.sh train-nn    # Neural Network
./run_ml.sh train-rf    # Random Forest
./run_ml.sh train-xgb   # XGBoost

# Manual training with options
python3 train.py --model nn --augment --n-samples 2000 --seed 42
```

### Evaluation

```bash
# Evaluate a trained model
./run_ml.sh evaluate models/nn_model_20231227_103045.h5

# Manual evaluation
python3 evaluate.py \
    --model-path models/nn_model_20231227_103045.h5 \
    --data-dir ../python123/sample_data
```

### Prediction

```bash
# Predict on sample data
./run_ml.sh predict models/xgb_model_20231227_103045.pkl

# Predict on custom data
python3 predict.py \
    --model models/nn_model_*.h5 \
    --original /path/to/original.csv \
    --damaged /path/to/damaged.csv \
    --repaired /path/to/repaired.csv \
    --output results.json
```

### Comparison

```bash
# Compare ML vs Traditional
./run_ml.sh compare models/nn_model_*.h5

# This will:
# 1. Run the traditional physics-based analyzer
# 2. Run the ML model
# 3. Generate comparison plots
# 4. Show side-by-side metrics
```

---

## 📂 Project Structure

```
ml123/
├── README.md              # Project overview
├── APPROACH.md            # Detailed explanation of methodology
├── QUICKSTART.md          # This file
├── requirements.txt       # Python dependencies
│
├── config.py              # Configuration (hyperparameters, paths)
├── utils.py               # Utility functions
│
├── feature_extractor.py   # Extract modal features from time-series
├── data_augmentation.py   # Generate synthetic training samples
├── models.py              # ML model architectures (NN, RF, XGBoost)
│
├── train.py               # Training pipeline
├── evaluate.py            # Model evaluation
├── predict.py             # Inference on new data
├── compare.py             # Compare ML vs Traditional
│
├── run_ml.sh              # Convenient runner script
│
├── models/                # Saved trained models
│   ├── nn_model_*.h5
│   ├── rf_model_*.pkl
│   ├── xgb_model_*.pkl
│   └── normalization_params.json
│
└── output/                # Results and visualizations
    ├── training_results_*.json
    ├── evaluation_results.png
    └── comparison_plot.png
```

---

## 🎯 What Each Model Does

### Neural Network (nn)
- **Best for:** Non-linear pattern learning
- **Architecture:** Dense layers [128→64→32→4] with dropout
- **Training:** Adam optimizer, early stopping
- **Use when:** You want best performance

### Random Forest (rf)
- **Best for:** Interpretability and robustness
- **Features:** 200 trees, provides feature importance
- **Training:** Fast, no hyperparameter tuning needed
- **Use when:** You need to understand which features matter

### XGBoost (xgb)
- **Best for:** Tabular feature data
- **Features:** Gradient boosting, state-of-art performance
- **Training:** Optimized for structured data
- **Use when:** You want competitive performance with speed

---

## 📊 Understanding the Output

### Quality Scores (0.0 to 1.0)

1. **Overall Score:** Weighted combination of all metrics
   - ≥0.95: Excellent repair
   - ≥0.85: Very Good
   - ≥0.70: Good
   - ≥0.50: Fair
   - <0.50: Poor

2. **Frequency Recovery:** How well natural frequencies returned to original
   - 1.0 = Perfect recovery
   - 0.0 = No recovery from damage

3. **Mode Shape Match:** Structural vibration pattern similarity (MAC)
   - 1.0 = Perfect match with original
   - 0.0 = Completely different

4. **Damping Recovery:** Energy dissipation characteristics
   - 1.0 = Damping fully restored
   - 0.0 = No recovery

### Example Output:
```
Metric                         Score
─────────────────────────────────────
Overall Quality Score          0.8734
Frequency Recovery             0.9123
Mode Shape Match               0.8856
Damping Recovery               0.7899
─────────────────────────────────────
Interpretation: Very Good
```

---

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Signal Processing
SAMPLING_RATE = 1000.0  # Hz
MIN_FREQ = 5.0          # Hz
MAX_FREQ = 400.0        # Hz
MAX_MODES = 5           # Number of modes to extract

# Data Augmentation
N_AUGMENTED_SAMPLES = 1000  # Synthetic samples to generate

# Neural Network
NN_CONFIG = {
    'hidden_layers': [128, 64, 32],
    'dropout_rate': 0.3,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 200,
}
```

---

## 🐛 Troubleshooting

### Issue: TensorFlow not found
```bash
pip install tensorflow>=2.10.0
```

### Issue: "No module named 'xgboost'"
```bash
pip install xgboost
```

### Issue: Training takes too long
```bash
# Reduce augmented samples
python3 train.py --model rf --augment --n-samples 100

# Or train without augmentation (faster but less accurate)
./run_ml.sh train-fast
```

### Issue: Out of memory
```bash
# Reduce batch size in config.py
NN_CONFIG['batch_size'] = 16  # Default is 32
```

### Issue: Model predictions seem wrong
```bash
# Check normalization parameters exist
ls models/normalization_params.json

# Re-train if needed
./run_ml.sh clean
./run_ml.sh train
```

---

## 📈 Tips for Best Results

### 1. **Always use augmentation for training**
   - Generates 1000+ samples from your 3 CSV files
   - Dramatically improves generalization

### 2. **Train all models and compare**
   - Different models excel at different patterns
   - Ensemble predictions can be even better

### 3. **Validate on different structures**
   - Test on structures not in training data
   - Check if predictions make engineering sense

### 4. **Tune hyperparameters**
   - Adjust `config.py` for your specific data
   - Try different augmentation levels

### 5. **Collect more real data when possible**
   - More diverse repair scenarios → better model
   - Fine-tune on domain-specific structures

---

## 🎓 Next Steps

After getting familiar with the basics:

1. **Collect more data:** Real repair scenarios improve accuracy
2. **Domain adaptation:** Fine-tune for specific structure types
3. **Uncertainty quantification:** Add prediction confidence intervals
4. **Active learning:** Identify which samples to label next
5. **Deploy:** Integrate into production pipeline

---

## 📞 Support

Questions? Check these files:
- `README.md` - Project overview
- `APPROACH.md` - Detailed methodology explanation
- `config.py` - All configurable parameters

---

**Happy training! 🎉**

*Built by Team HEXAGON - ML Edition*
