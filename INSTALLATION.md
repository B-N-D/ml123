# 🔧 Installation Guide

Complete setup instructions for the ML-Based Structural Repair Quality Analyzer.

## Prerequisites

- **Python 3.8+** (recommended: Python 3.9 or 3.10)
- **pip** package manager
- **Git** (optional, for version control)

## Quick Installation

### Option 1: Standard Installation (Recommended)

```bash
# Navigate to project directory
cd ml123

# Install all dependencies
pip install -r requirements.txt

# Verify installation
python3 -c "import numpy, pandas, scipy, sklearn, tensorflow, xgboost; print('✓ All packages installed successfully!')"
```

### Option 2: Step-by-Step Installation

If the standard installation fails, try installing packages individually:

```bash
# Core data science packages
pip install numpy>=1.21.0 scipy>=1.7.0 pandas>=1.3.0

# Machine learning
pip install scikit-learn>=1.0.0

# Deep learning (choose one)
pip install tensorflow>=2.10.0
# OR for Apple Silicon Macs:
# pip install tensorflow-macos tensorflow-metal

# Gradient boosting
pip install xgboost>=1.7.0

# Visualization
pip install matplotlib>=3.4.0 seaborn>=0.11.0

# Utilities
pip install colorama>=0.4.4 tqdm>=4.62.0 joblib>=1.1.0
```

### Option 3: Using Virtual Environment (Best Practice)

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
# venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Option 4: Using Conda

```bash
# Create conda environment
conda create -n repair_analyzer python=3.9

# Activate environment
conda activate repair_analyzer

# Install packages
conda install numpy scipy pandas scikit-learn matplotlib seaborn
pip install tensorflow xgboost colorama tqdm joblib
```

## Verification

After installation, verify everything works:

```bash
# Check Python version
python3 --version

# Test core packages
python3 -c "import numpy; print(f'NumPy {numpy.__version__}')"
python3 -c "import pandas; print(f'Pandas {pandas.__version__}')"
python3 -c "import sklearn; print(f'scikit-learn {sklearn.__version__}')"
python3 -c "import tensorflow; print(f'TensorFlow {tensorflow.__version__}')"
python3 -c "import xgboost; print(f'XGBoost {xgboost.__version__}')"

# Test project imports
python3 -c "from utils import print_success; print_success('All imports working!')"
python3 -c "from feature_extractor import FeatureExtractor; print('✓ Feature extractor OK')"
python3 -c "from models import create_hybrid_nn; print('✓ Models OK')"
```

## Common Issues and Solutions

### Issue 1: TensorFlow Installation Fails

**Solution for older CPUs (no AVX support):**
```bash
# Use an older version
pip install tensorflow==2.5.0
```

**Solution for Apple Silicon Macs:**
```bash
pip install tensorflow-macos tensorflow-metal
```

### Issue 2: XGBoost Import Error

```bash
# Try reinstalling
pip uninstall xgboost
pip install xgboost --no-cache-dir
```

### Issue 3: Permission Errors

```bash
# Use user installation
pip install --user -r requirements.txt
```

### Issue 4: pip is outdated

```bash
# Upgrade pip first
python3 -m pip install --upgrade pip setuptools wheel
```

### Issue 5: Conflicting Packages

```bash
# Clean install in fresh environment
python3 -m venv fresh_env
source fresh_env/bin/activate
pip install -r requirements.txt
```

## Testing the Installation

Run the quick test script:

```bash
# Test basic functionality (no training)
python3 feature_extractor.py --help
python3 train.py --help
python3 evaluate.py --help
python3 predict.py --help
python3 report_generator.py --help

# Test with sample data (if available)
python3 validate_data.py --data-dir ../python123/sample_data
```

## Platform-Specific Notes

### Linux (Ubuntu/Debian)
```bash
# Install system dependencies
sudo apt-get update
sudo apt-get install python3-pip python3-dev

# May need these for some packages
sudo apt-get install build-essential libatlas-base-dev gfortran
```

### macOS
```bash
# Install Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Python
brew install python@3.9

# For Apple Silicon Macs with TensorFlow
pip install tensorflow-macos tensorflow-metal
```

### Windows
```bash
# Use PowerShell or Command Prompt
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# If you encounter path issues, add Python to PATH during installation
```

## GPU Support (Optional)

For faster training with NVIDIA GPUs:

```bash
# Install CUDA-enabled TensorFlow
pip install tensorflow-gpu

# Verify GPU is detected
python3 -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

## Minimal Installation (CPU-only, no deep learning)

If you only want to use Random Forest and XGBoost (no neural networks):

```bash
# Install core packages only
pip install numpy scipy pandas scikit-learn xgboost matplotlib joblib colorama tqdm

# Train with RF/XGBoost only
python3 train.py --model rf --augment
python3 train.py --model xgb --augment
```

## Post-Installation Steps

1. **Verify data directory structure:**
   ```bash
   ls -la ../python123/sample_data/
   # Should show: original.csv, damaged.csv, repaired.csv
   ```

2. **Create output directories:**
   ```bash
   mkdir -p output models
   ```

3. **Run a quick test:**
   ```bash
   ./run_ml.sh install  # Ensures everything is installed
   ```

## Updating Dependencies

To update all packages to the latest compatible versions:

```bash
pip install --upgrade -r requirements.txt
```

## Uninstallation

```bash
# If using virtual environment
deactivate
rm -rf venv/

# Remove project outputs
rm -rf output/ models/

# Keep source code, just remove installed packages
pip uninstall -r requirements.txt -y
```

## Getting Help

If you encounter issues:

1. Check the error message carefully
2. Verify Python version: `python3 --version`
3. Check pip version: `pip --version`
4. Try installing in a fresh virtual environment
5. Search for the specific error message online
6. Check TensorFlow/scikit-learn installation guides for your platform

## Resource Requirements

- **Disk Space:** ~2-3 GB for all dependencies
- **RAM:** Minimum 4 GB, recommended 8 GB+
- **Training Time:** 
  - Without augmentation: ~10 seconds
  - With 1000 samples: ~5-10 minutes (CPU)
  - With GPU: ~1-2 minutes

## Next Steps

After successful installation:

1. Read `START_HERE.md` for project overview
2. Read `QUICKSTART.md` for usage examples
3. Run `./run_ml.sh train` to train your first model
4. Explore `REAL_DATA_WORKFLOW.md` for working with real data

---

**Need more help?** Check the project documentation or open an issue.
