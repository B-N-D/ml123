# 🔍 Troubleshooting Guide

Common issues and their solutions for the ML-Based Structural Repair Quality Analyzer.

## Table of Contents
1. [Installation Issues](#installation-issues)
2. [Runtime Errors](#runtime-errors)
3. [Data Issues](#data-issues)
4. [Model Training Problems](#model-training-problems)
5. [Performance Issues](#performance-issues)

---

## Installation Issues

### Problem: `ModuleNotFoundError: No module named 'sklearn'`

**Solution:**
```bash
pip install scikit-learn
```

**Why it happens:** The package is called `scikit-learn` but imported as `sklearn`.

---

### Problem: `ModuleNotFoundError: No module named 'tensorflow'`

**Solutions:**

**Standard installation:**
```bash
pip install tensorflow
```

**For Apple Silicon Macs:**
```bash
pip install tensorflow-macos tensorflow-metal
```

**For older CPUs without AVX:**
```bash
pip install tensorflow==2.5.0
```

**Skip TensorFlow (use RF/XGBoost only):**
- Edit `train.py` and only use `--model rf` or `--model xgb`
- Neural network features will be disabled, but other models work fine

---

### Problem: `ImportError: DLL load failed` (Windows)

**Solution:**
```bash
# Install Microsoft Visual C++ Redistributable
# Download from: https://aka.ms/vs/17/release/vc_redist.x64.exe

# Or reinstall packages
pip install --force-reinstall --no-cache-dir tensorflow scikit-learn
```

---

### Problem: pip install hangs or is very slow

**Solution:**
```bash
# Use a faster mirror
pip install -r requirements.txt -i https://pypi.org/simple

# Or install without cache
pip install --no-cache-dir -r requirements.txt
```

---

## Runtime Errors

### Problem: `FileNotFoundError: ../python123/sample_data/original.csv`

**Solution:**

The data directory path in `config.py` may be incorrect.

**Option 1: Fix the path**
```python
# Edit config.py, line 7
DATA_DIR = os.path.join(PROJECT_ROOT, '..', 'python123', 'sample_data')
# Change to your actual data path, e.g.:
DATA_DIR = '/path/to/your/data'
```

**Option 2: Use command-line arguments**
```bash
python3 train.py --data-dir /path/to/your/data --model rf
```

**Option 3: Create symbolic link**
```bash
ln -s /actual/data/path ../python123/sample_data
```

---

### Problem: `ValueError: could not convert string to float`

**Solution:**

Your CSV file has non-numeric data.

```bash
# Check your CSV file
head -5 your_file.csv

# Ensure:
# 1. No header row (or it's properly skipped)
# 2. All values are numeric
# 3. No missing values (NaN, empty cells)
# 4. Columns are comma-separated
```

**Fix CSV:**
```python
import pandas as pd
df = pd.read_csv('your_file.csv')
# Remove non-numeric columns
df = df.select_dtypes(include=[np.number])
# Remove rows with NaN
df = df.dropna()
# Save cleaned version
df.to_csv('cleaned_file.csv', index=False, header=False)
```

---

### Problem: `MemoryError` during training

**Solutions:**

**Reduce augmentation samples:**
```bash
python3 train.py --model nn --augment --n-samples 100
# Instead of default 1000
```

**Use smaller batch size:**
Edit `config.py`:
```python
NN_CONFIG = {
    'batch_size': 16,  # Reduce from 32
    # ...
}
```

**Close other applications:**
```bash
# Free up memory before running
```

---

### Problem: `WARNING: TensorFlow not available`

**This is OK!** The system is designed to work without TensorFlow.

**You can still use:**
- Random Forest models
- XGBoost models
- Traditional signal processing approach

**To train without neural networks:**
```bash
python3 train.py --model rf --augment
python3 train.py --model xgb --augment
```

---

## Data Issues

### Problem: "Data shape mismatch" errors

**Solution:**

Ensure all three CSV files have:
- Same number of rows (time samples)
- Same number of columns (sensors)

```bash
# Check file shapes
python3 -c "
import pandas as pd
print('Original:', pd.read_csv('original.csv').shape)
print('Damaged:', pd.read_csv('damaged.csv').shape)
print('Repaired:', pd.read_csv('repaired.csv').shape)
"
```

**To fix:**
```python
# Trim all to same length
import pandas as pd
dfs = [pd.read_csv(f) for f in ['original.csv', 'damaged.csv', 'repaired.csv']]
min_len = min(len(df) for df in dfs)
for i, name in enumerate(['original.csv', 'damaged.csv', 'repaired.csv']):
    dfs[i].iloc[:min_len].to_csv(f'fixed_{name}', index=False)
```

---

### Problem: "No peaks found" warning

**Cause:** Signal may be too noisy or frequencies outside expected range.

**Solutions:**

**Adjust signal processing parameters in `config.py`:**
```python
MIN_FREQ = 1.0  # Lower if expecting low frequencies
MAX_FREQ = 500.0  # Higher if needed
MIN_PEAK_REL_HEIGHT = 0.05  # Lower to detect smaller peaks
```

**Check your data:**
```bash
python3 validate_data.py --data-dir /path/to/data
# This will plot the signals and FFT
```

---

### Problem: Results don't make sense (all scores near 0 or 1)

**Possible causes:**

1. **Insufficient training data** - Use data augmentation
2. **Data not properly normalized** - System should handle this automatically
3. **All samples are too similar** - Need more varied examples

**Solutions:**
```bash
# Use more augmentation
python3 train.py --model nn --augment --n-samples 1000

# Check if augmentation is working
python3 -c "
from data_augmentation import DataAugmenter
augmenter = DataAugmenter()
print('Augmentation configured correctly')
"
```

---

## Model Training Problems

### Problem: Training is very slow

**Solutions:**

**Use fewer augmentation samples:**
```bash
python3 train.py --model nn --augment --n-samples 100
```

**Train specific model only:**
```bash
python3 train.py --model rf  # Fastest
# Instead of --model all
```

**Use XGBoost instead of neural network:**
```bash
python3 train.py --model xgb --augment
# Generally faster than neural networks
```

---

### Problem: Model won't converge / Loss stays high

**Solutions:**

**Adjust learning rate in `config.py`:**
```python
NN_CONFIG = {
    'learning_rate': 0.0001,  # Lower from 0.001
    'epochs': 300,  # Increase from 200
    # ...
}
```

**Try different model:**
```bash
# XGBoost is more robust
python3 train.py --model xgb --augment
```

---

### Problem: `ValueError: Shapes are incompatible`

**Cause:** Feature extraction produced unexpected dimensions.

**Solution:**
```bash
# Check feature extraction
python3 -c "
from feature_extractor import FeatureExtractor
from utils import load_csv_data
extractor = FeatureExtractor()
original = load_csv_data('path/to/original.csv')
damaged = load_csv_data('path/to/damaged.csv')
repaired = load_csv_data('path/to/repaired.csv')
result = extractor.extract_features_from_states(original, damaged, repaired)
print('Feature shape:', result['features'].shape)
"
```

---

### Problem: `model.h5` or `.pkl` files not created

**Check:**
1. Do you have write permissions in the `models/` directory?
2. Did training complete without errors?
3. Is there enough disk space?

**Solution:**
```bash
# Ensure output directory exists
mkdir -p models output

# Check permissions
ls -la models/

# Run with explicit output path
python3 train.py --model rf --output-dir ./my_models
```

---

## Performance Issues

### Problem: Predictions seem random or inaccurate

**Causes:**
1. Not enough training data
2. Model not trained long enough
3. Data quality issues

**Solutions:**

**Use more augmentation:**
```bash
python3 train.py --model nn --augment --n-samples 2000
```

**Ensemble multiple models:**
```bash
# Train all models
python3 train.py --model all --augment

# Average their predictions
python3 compare.py --ml-model models/nn_model_*.h5
```

**Validate your data first:**
```bash
python3 validate_data.py --data-dir /path/to/data
# Check if signals look reasonable
```

---

### Problem: Different runs give very different results

**Cause:** Random initialization and small dataset.

**Solutions:**

**Use fixed random seed** (already in code):
```python
# In train.py - seeds are set automatically
RANDOM_SEED = 42
```

**Use ensemble methods:**
```bash
# Random Forest and XGBoost are more stable
python3 train.py --model rf --augment
python3 train.py --model xgb --augment
```

**Train multiple times and average:**
```bash
for i in {1..5}; do
    python3 train.py --model nn --augment --n-samples 1000
done
# Then use the best performing model
```

---

## Platform-Specific Issues

### macOS: `zsh: permission denied: ./run_ml.sh`

**Solution:**
```bash
chmod +x run_ml.sh
./run_ml.sh train
```

---

### Windows: Scripts don't run

**Solution:**
```bash
# Use Python directly instead of shell scripts
python train.py --model all --augment

# Or use PowerShell
powershell -ExecutionPolicy Bypass -File .\run_ml.ps1
```

---

### Linux: `libgomp` error with XGBoost

**Solution:**
```bash
sudo apt-get install libgomp1
```

---

## Still Having Issues?

### Debug Mode

Run with verbose output:
```bash
python3 -u train.py --model nn --augment 2>&1 | tee debug.log
```

### Check System Information

```bash
python3 -c "
import sys, platform
print(f'Python: {sys.version}')
print(f'Platform: {platform.platform()}')
print(f'Architecture: {platform.architecture()}')
"
```

### Minimal Test

Create a minimal test script:
```python
# test_minimal.py
import numpy as np
from sklearn.ensemble import RandomForestRegressor

X = np.random.rand(100, 10)
y = np.random.rand(100, 4)

model = RandomForestRegressor()
model.fit(X, y)
predictions = model.predict(X[:5])
print('✓ Basic ML pipeline works!')
print('Predictions shape:', predictions.shape)
```

```bash
python3 test_minimal.py
```

---

## Quick Checklist

Before reporting an issue, verify:

- [ ] Python 3.8+ installed
- [ ] All dependencies installed: `pip install -r requirements.txt`
- [ ] Data files exist and are readable
- [ ] Output directories created: `mkdir -p models output`
- [ ] Sufficient disk space (>2GB free)
- [ ] Sufficient RAM (>4GB available)
- [ ] Tried running the validation script: `python3 validate_data.py`

---

## Getting Additional Help

If none of these solutions work:

1. **Check the error message carefully** - Often contains the solution
2. **Read the documentation**: START_HERE.md, QUICKSTART.md
3. **Try a minimal example** first before complex training
4. **Isolate the problem** - Does feature extraction work? Does data loading work?
5. **Check package versions** - Some combinations may be incompatible

---

*Last updated: 2025-12-27*
