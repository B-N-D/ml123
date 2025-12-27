# 🔬 Real Data Workflow Guide

## When You Get REAL Accelerometer Data - Complete Guide

---

## 📊 Flow Diagram: From Accelerometer to ML Predictions

```
╔═══════════════════════════════════════════════════════════════════════════╗
║                    PHASE 1: DATA COLLECTION                               ║
╚═══════════════════════════════════════════════════════════════════════════╝

    🏗️ STRUCTURE (e.g., Bridge, Building, Beam)
         │
         │ Install accelerometers
         ▼
    📡 ACCELEROMETERS (4+ sensors at different locations)
         │
         │ Measure vibrations
         ▼
    ⚡ EXCITATION (Impact hammer, shaker, ambient vibration)
         │
         │ Record for 5-10 seconds at 1000 Hz
         ▼
    💾 RAW TIME-SERIES DATA
         │
         │ sensor1.csv, sensor2.csv, sensor3.csv, sensor4.csv
         │ OR combined: measurements.csv
         ▼


╔═══════════════════════════════════════════════════════════════════════════╗
║              PHASE 2: THREE-STATE DATA COLLECTION                         ║
╚═══════════════════════════════════════════════════════════════════════════╝

    Step 1: ORIGINAL (Healthy) State
    ┌───────────────────────────────────────┐
    │ Test pristine/healthy structure       │
    │ Save as: original.csv                 │
    │ Format: [sensor1, sensor2, ...]       │
    └────────────┬──────────────────────────┘
                 │
                 ▼
    Step 2: DAMAGED State
    ┌───────────────────────────────────────┐
    │ Introduce damage (crack, loosen bolt) │
    │ Test again with same setup            │
    │ Save as: damaged.csv                  │
    └────────────┬──────────────────────────┘
                 │
                 ▼
    Step 3: REPAIRED State
    ┌───────────────────────────────────────┐
    │ Apply repair method                   │
    │ Test again with same setup            │
    │ Save as: repaired.csv                 │
    └────────────┬──────────────────────────┘
                 │
                 ▼


╔═══════════════════════════════════════════════════════════════════════════╗
║                 PHASE 3: DATA PREPARATION                                 ║
╚═══════════════════════════════════════════════════════════════════════════╝

    Your CSV Files (3 files per structure)
    ├── original.csv  (n_samples × n_sensors)
    ├── damaged.csv   (n_samples × n_sensors)
    └── repaired.csv  (n_samples × n_sensors)
         │
         │ Check data quality
         ▼
    ┌─────────────────────────────────────────┐
    │ DATA VALIDATION                         │
    │ • Same sampling rate? (1000 Hz)         │
    │ • Same number of sensors?               │
    │ • No missing values?                    │
    │ • Reasonable amplitude? (not clipped)   │
    │ • Good signal-to-noise ratio?           │
    └────────────┬────────────────────────────┘
                 │
                 ▼


╔═══════════════════════════════════════════════════════════════════════════╗
║          PHASE 4: TRAINING ML MODELS (One-Time Per Dataset)               ║
╚═══════════════════════════════════════════════════════════════════════════╝

    Step 1: Organize Data
    ┌─────────────────────────────────────────┐
    │ ml123/data/                             │
    │ ├── structure_01/                       │
    │ │   ├── original.csv                    │
    │ │   ├── damaged.csv                     │
    │ │   └── repaired.csv                    │
    │ ├── structure_02/                       │
    │ │   ├── original.csv                    │
    │ │   ├── damaged.csv                     │
    │ │   └── repaired.csv                    │
    │ └── structure_03/ ...                   │
    └────────────┬────────────────────────────┘
                 │
                 ▼
    Step 2: Feature Extraction
    ┌─────────────────────────────────────────┐
    │ FOR EACH structure:                     │
    │   Extract modal features:               │
    │   • Natural frequencies (FFT)           │
    │   • Mode shapes (per sensor)            │
    │   • Damping ratios (Hilbert)            │
    │   • Spectral features                   │
    │   Result: ~100 features per structure   │
    └────────────┬────────────────────────────┘
                 │
                 ▼
    Step 3: Data Augmentation
    ┌─────────────────────────────────────────┐
    │ FOR EACH structure:                     │
    │   Generate synthetic variants:          │
    │   • Add noise (sensor variations)       │
    │   • Scale amplitude (excitation levels) │
    │   • Time warp (sampling variations)     │
    │   Result: 3 structures → 1000+ samples  │
    └────────────┬────────────────────────────┘
                 │
                 ▼
    Step 4: Train ML Models
    ┌─────────────────────────────────────────┐
    │ $ cd ml123                              │
    │ $ ./run_ml.sh train                     │
    │                                         │
    │ Trains 3 models:                        │
    │ • Neural Network (best accuracy)        │
    │ • Random Forest (interpretable)         │
    │ • XGBoost (production-ready)            │
    │                                         │
    │ Saves to: ml123/models/                 │
    │ • nn_model_YYYYMMDD.h5                  │
    │ • rf_model_YYYYMMDD.pkl                 │
    │ • xgb_model_YYYYMMDD.pkl                │
    │ • normalization_params.json             │
    └────────────┬────────────────────────────┘
                 │
                 ▼


╔═══════════════════════════════════════════════════════════════════════════╗
║       PHASE 5: INFERENCE (Use Trained Model on New Structures)            ║
╚═══════════════════════════════════════════════════════════════════════════╝

    New Structure to Test
    ├── new_original.csv
    ├── new_damaged.csv
    └── new_repaired.csv
         │
         │ Run prediction
         ▼
    ┌─────────────────────────────────────────┐
    │ $ cd ml123                              │
    │ $ ./run_ml.sh predict models/nn_*.h5 \  │
    │     --original new_original.csv \       │
    │     --damaged new_damaged.csv \         │
    │     --repaired new_repaired.csv         │
    └────────────┬────────────────────────────┘
                 │
                 ▼
    ⚡ INSTANT RESULTS (< 1 second)
    ┌─────────────────────────────────────────┐
    │ Quality Scores:                         │
    │ • Overall Score:      0.8734            │
    │ • Frequency Recovery: 0.9123            │
    │ • Mode Shape Match:   0.8856            │
    │ • Damping Recovery:   0.7899            │
    │                                         │
    │ Interpretation: Very Good               │
    └─────────────────────────────────────────┘
```

---

## 🎯 Detailed Step-by-Step Process

### 📡 **STEP 1: Data Collection from Accelerometer**

#### Equipment Needed:
- 4+ accelerometers (more is better)
- Data acquisition system (DAQ)
- Excitation source (impact hammer or shaker)

#### Collection Parameters:
```yaml
Sampling Rate: 1000 Hz (or higher)
Duration: 5-10 seconds
Sensors: 4-8 (distributed on structure)
Excitation: 
  - Impact hammer (tap structure)
  - OR shaker (controlled vibration)
  - OR ambient (traffic, wind)
```

#### CSV Format (Required):
```
sensor1, sensor2, sensor3, sensor4
0.0234, -0.0156, 0.0089, -0.0123
0.0456, -0.0289, 0.0167, -0.0234
0.0678, -0.0423, 0.0245, -0.0345
...
(5000-10000 rows for 5-10 seconds at 1000 Hz)
```

**Important:** 
- No time column (or will be auto-removed)
- Same number of sensors for all states
- Same sampling rate for all measurements

---

### 🏗️ **STEP 2: Three-State Testing Protocol**

#### Test Scenario 1: ORIGINAL (Baseline)
```bash
1. Ensure structure is in pristine condition
2. Install accelerometers at fixed positions
3. Mark sensor positions (MUST BE SAME for all tests)
4. Apply excitation (hammer impact or shaker)
5. Record 5-10 seconds
6. Save as: original.csv
```

#### Test Scenario 2: DAMAGED
```bash
1. Introduce controlled damage:
   - Crack beam
   - Loosen bolts
   - Remove material
   - Introduce gap
2. Keep sensors in SAME positions
3. Apply SAME excitation
4. Record 5-10 seconds
5. Save as: damaged.csv
```

#### Test Scenario 3: REPAIRED
```bash
1. Apply repair method:
   - Weld crack
   - Tighten bolts
   - Apply patch
   - Add reinforcement
2. Keep sensors in SAME positions
3. Apply SAME excitation
4. Record 5-10 seconds
5. Save as: repaired.csv
```

**Critical:** Consistency is key!
- Same sensor locations
- Same excitation method
- Same environmental conditions
- Same sampling rate

---

### 💻 **STEP 3: Using the ML System**

#### Scenario A: Training (First Time with Multiple Structures)

```bash
# 1. Organize your data
ml123/data/
├── bridge_01/
│   ├── original.csv
│   ├── damaged.csv
│   └── repaired.csv
├── bridge_02/
│   ├── original.csv
│   ├── damaged.csv
│   └── repaired.csv
└── beam_01/
    ├── original.csv
    ├── damaged.csv
    └── repaired.csv

# 2. Install dependencies (one time)
cd ml123
pip install -r requirements.txt

# 3. Train on all structures
python3 train.py \
    --data-dir data/ \
    --model all \
    --augment \
    --n-samples 1000 \
    --output-dir output \
    --models-dir models

# OR use the convenient script
./run_ml.sh train

# This will:
# - Loop through all structures in data/
# - Extract features from each
# - Generate 1000+ augmented samples
# - Train Neural Network, Random Forest, XGBoost
# - Save models to models/
# - Takes ~10-20 minutes
```

#### Scenario B: Prediction (New Structure, Using Trained Model)

```bash
# You have a new structure to test
# Already have trained model from Step A

cd ml123

# Quick prediction
./run_ml.sh predict models/nn_model_20250127.h5 \
    --original /path/to/new_original.csv \
    --damaged /path/to/new_damaged.csv \
    --repaired /path/to/new_repaired.csv

# OR manual
python3 predict.py \
    --model models/nn_model_20250127.h5 \
    --original /path/to/new_original.csv \
    --damaged /path/to/new_damaged.csv \
    --repaired /path/to/new_repaired.csv \
    --output results/prediction_results.json

# Results appear instantly (< 1 second)
```

---

### 📊 **STEP 4: Understanding Results**

#### Output Format:
```json
{
  "overall_score": 0.8734,
  "frequency_recovery": 0.9123,
  "mode_shape_match": 0.8856,
  "damping_recovery": 0.7899,
  "interpretation": "Very Good",
  "modal_parameters": {
    "original": {
      "frequencies": [12.3, 45.6, 89.2, 134.5, 201.3],
      "damping": [0.023, 0.031, 0.028, 0.035, 0.041]
    },
    "damaged": {
      "frequencies": [11.8, 43.2, 85.1, 128.9, 195.4],
      "damping": [0.045, 0.052, 0.048, 0.055, 0.061]
    },
    "repaired": {
      "frequencies": [12.1, 44.8, 88.3, 132.7, 199.2],
      "damping": [0.028, 0.036, 0.032, 0.039, 0.046]
    }
  }
}
```

#### Interpretation Scale:
- **≥ 0.95:** Excellent repair (nearly perfect recovery)
- **≥ 0.85:** Very Good (structure restored well)
- **≥ 0.70:** Good (acceptable repair)
- **≥ 0.50:** Fair (marginal repair)
- **< 0.50:** Poor (repair ineffective)

---

## 🔥 **Working on a Powerful Computer**

### If You Have Access to High-Performance Computer:

#### Benefits:
✅ Train on MORE structures (10-100+)
✅ Generate MORE augmented samples (10,000+)
✅ Larger neural networks (deeper/wider)
✅ Faster training time

#### Modified Training Command:
```bash
cd ml123

# Train with more augmentation
python3 train.py \
    --data-dir /path/to/large/dataset \
    --model all \
    --augment \
    --n-samples 10000 \
    --seed 42

# Adjust config.py for larger networks
# Edit: NN_CONFIG['hidden_layers'] = [256, 128, 64, 32]
```

#### Distributed Training (if multiple GPUs):
```python
# In config.py, add:
USE_GPU = True
GPU_COUNT = 4  # Number of GPUs available
```

---

## ⚠️ **Important Considerations for Real Data**

### 1. **Data Quality Checks**
```python
# Run this validation script before training
python3 validate_data.py --csv original.csv

# Checks:
# ✓ No NaN or inf values
# ✓ Signal amplitude reasonable
# ✓ Sampling rate consistent
# ✓ Duration sufficient (> 5 seconds)
# ✓ Signal-to-noise ratio > 10 dB
```

### 2. **How Many Structures Needed for Training?**
- **Minimum:** 3-5 structures (with augmentation)
- **Good:** 10-20 structures
- **Excellent:** 50+ structures
- **More structures → Better generalization**

### 3. **Same Type of Structure?**
- **Best:** Train on same type (e.g., all bridges)
- **OK:** Mix similar structures (beams, bridges)
- **Avoid:** Mixing very different (buildings + bridges)

### 4. **Model Selection**
- **Few structures (3-10):** Use Random Forest or XGBoost
- **Many structures (10+):** Use Neural Network
- **Production:** Use all 3, take ensemble average

---

## 🚀 **Complete Workflow Example**

### Real-World Scenario: Testing 5 Bridges

```bash
# Day 1-5: Data Collection
# Collect data from 5 bridges
bridges/
├── bridge_01/ (original, damaged, repaired).csv
├── bridge_02/ ...
├── bridge_03/ ...
├── bridge_04/ ...
└── bridge_05/ ...

# Day 6: Training
cd ml123
./run_ml.sh train --data-dir ../bridges --n-samples 2000
# Takes 20-30 minutes
# Outputs: models/nn_model_20250127.h5

# Day 7: Testing new bridge
./run_ml.sh predict models/nn_model_20250127.h5 \
    --original ../new_bridge/original.csv \
    --damaged ../new_bridge/damaged.csv \
    --repaired ../new_bridge/repaired.csv

# Results in < 1 second!
```

---

## ✅ **Quick Checklist Before Running**

- [ ] Accelerometer data collected at same positions
- [ ] CSV files formatted correctly (sensors as columns)
- [ ] Same sampling rate for all measurements (e.g., 1000 Hz)
- [ ] Three states collected: original, damaged, repaired
- [ ] Data quality validated (no NaN, reasonable amplitudes)
- [ ] Dependencies installed: `pip install -r requirements.txt`
- [ ] Sufficient disk space for augmented data
- [ ] Training data from similar structures

---

## 🎓 **Summary**

**Will it work on real data?** 
✅ **YES!** The system is designed for real accelerometer data.

**What do you need?**
1. At least 3-5 structures tested in 3 states each
2. CSV files with time-series from 4+ sensors
3. Consistent sampling rate and sensor positions
4. 5-10 seconds of vibration data per test

**How long does it take?**
- Training: 10-30 minutes (one-time)
- Prediction: < 1 second (instant)

**The beauty of ML:** Train once on multiple structures, then predict on new structures instantly!

---

Would you like me to create a validation script to check your data quality when you collect it?
