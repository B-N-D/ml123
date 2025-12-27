# 🚀 Complete Workflow Guide - One Command Analysis

## The Simplest Way to Run Everything

You now have a **single command** that does **everything automatically**:

```bash
./run_complete_analysis.sh
```

That's it! This one command will:
1. ✓ Check and install dependencies
2. ✓ Validate your data
3. ✓ Train ML models
4. ✓ Evaluate performance
5. ✓ Generate predictions
6. ✓ Create comprehensive reports (Markdown + Typst/PDF)

---

## 📁 Setup: Where to Put Your Data

### Step 1: Place Your CSV Files

Put your three CSV files in the `data_input/` folder:

```
data_input/
├── original.csv   ← Original/undamaged structure
├── damaged.csv    ← Damaged structure
└── repaired.csv   ← Repaired structure
```

### CSV File Requirements:
- Comma-separated accelerometer data
- Same number of columns (sensors) in all three files
- At least 3 seconds of data (3000+ rows at 1000 Hz)
- Numeric values only (no missing data)

**Example CSV format:**
```
sensor1, sensor2, sensor3, sensor4
0.0012, 0.0015, 0.0011, 0.0013
0.0013, 0.0016, 0.0012, 0.0014
...
```

---

## 🎯 Running the Complete Analysis

### One Command Does Everything:

```bash
./run_complete_analysis.sh
```

### What Happens:

**Phase 1: Dependency Check (1-2 minutes)**
- Checks Python version
- Verifies/installs required packages
- Confirms TensorFlow, scikit-learn, XGBoost available

**Phase 2: Data Validation (10 seconds)**
- Reads your CSV files from `data_input/`
- Validates data quality and format
- Checks signal characteristics

**Phase 3: Model Training (5-10 minutes)**
- Extracts physics-informed features
- Generates 1000 synthetic samples (data augmentation)
- Trains Neural Network, Random Forest, and XGBoost
- Saves models to `models/` directory

**Phase 4: Evaluation (10 seconds)**
- Tests all trained models
- Calculates performance metrics
- Compares model accuracy

**Phase 5: Predictions (5 seconds)**
- Uses best model for predictions
- Generates quality scores
- Compares with traditional physics-based approach

**Phase 6: Report Generation (10 seconds)**
- Creates Markdown report
- Generates Typst report
- Compiles to PDF (if Typst installed)

### Total Time: **~10-15 minutes**

---

## 📊 What You Get

After completion, you'll have:

### 1. **Prediction Results**
```
output/prediction_results.json
```
Contains:
- Overall quality score (0-1)
- Frequency recovery score
- Mode shape match score
- Damping recovery score
- Interpretation (Excellent/Good/Fair/Poor)

### 2. **Reports**
```
output/reports/
├── prediction_report_TIMESTAMP.md    ← Markdown report
├── analysis_report_TIMESTAMP.typ     ← Typst source
└── analysis_report_TIMESTAMP.pdf     ← PDF report (if Typst installed)
```

### 3. **Trained Models**
```
models/
├── nn_model_TIMESTAMP.h5          ← Neural Network
├── rf_model_TIMESTAMP.pkl         ← Random Forest
├── xgb_model_TIMESTAMP.pkl        ← XGBoost
└── normalization_params.json      ← Feature scaling parameters
```

### 4. **Logs**
```
output/
├── training_log.txt          ← Training details
├── validation_report.txt     ← Data validation results
└── comparison_results.txt    ← ML vs Traditional comparison
```

---

## 📖 Understanding Your Results

### Quality Score Interpretation:

| Score Range | Rating | Meaning |
|-------------|--------|---------|
| 0.95 - 1.00 | **Excellent** | ✓ Structure fully restored |
| 0.85 - 0.95 | **Very Good** | ✓ Minor deviations acceptable |
| 0.70 - 0.85 | **Good** | ◉ Monitoring recommended |
| 0.50 - 0.70 | **Fair** | ⚠ Further inspection needed |
| 0.00 - 0.50 | **Poor** | ✗ Immediate attention required |

### Four Key Metrics:

1. **Overall Quality Score** - Combined assessment of repair effectiveness
2. **Frequency Recovery** - How well natural frequencies match original
3. **Mode Shape Match** - Similarity of vibration patterns
4. **Damping Recovery** - Energy dissipation characteristics

---

## 🔧 Customization Options

### If You Want to Customize:

The script uses sensible defaults, but you can modify:

**1. Number of augmented samples:**
Edit `run_complete_analysis.sh`, line with `--n-samples`:
```bash
--n-samples 2000  # More samples = better accuracy, longer training
```

**2. Which models to train:**
Edit to train specific models only:
```bash
--model nn     # Neural Network only
--model rf     # Random Forest only
--model xgb    # XGBoost only
--model all    # All models (default)
```

**3. Signal processing parameters:**
Edit `config.py`:
```python
SAMPLING_RATE = 1000.0  # Your actual sampling rate
MIN_FREQ = 5.0          # Minimum frequency to analyze
MAX_FREQ = 400.0        # Maximum frequency to analyze
```

---

## 🎨 Viewing Your Reports

### PDF Report (Best):
```bash
# On Linux
xdg-open output/reports/analysis_report_*.pdf

# On macOS
open output/reports/analysis_report_*.pdf

# On Windows
start output/reports/analysis_report_*.pdf
```

### Markdown Report:
```bash
# View in terminal
cat output/reports/prediction_report_*.md

# Or open in any text editor
code output/reports/prediction_report_*.md
```

---

## ⚡ Quick Examples

### Example 1: First Time Use
```bash
# 1. Place your CSV files in data_input/
cp your_data/original.csv data_input/
cp your_data/damaged.csv data_input/
cp your_data/repaired.csv data_input/

# 2. Run everything
./run_complete_analysis.sh

# 3. View your PDF report
open output/reports/analysis_report_*.pdf
```

### Example 2: Re-run with New Data
```bash
# Replace CSV files
cp new_data/*.csv data_input/

# Run again (uses existing dependencies)
./run_complete_analysis.sh
```

### Example 3: Use Sample Data
```bash
# No files in data_input/? The script automatically uses sample data
./run_complete_analysis.sh
```

---

## 🛠️ Troubleshooting

### "Missing CSV files" Error
**Solution:**
```bash
# Make sure files are named correctly
ls data_input/
# Should show: original.csv, damaged.csv, repaired.csv
```

### Dependencies Installation Fails
**Solution:**
```bash
# Manual installation
pip install -r requirements.txt

# Then run script again
./run_complete_analysis.sh
```

### "Permission Denied" Error
**Solution:**
```bash
chmod +x run_complete_analysis.sh
./run_complete_analysis.sh
```

### Typst PDF Not Generated
**That's OK!** You'll still get a Markdown report. To get PDF:
```bash
# Install Typst
curl -fsSL https://typst.app/install.sh | sh

# Run again
./run_complete_analysis.sh
```

---

## 📋 Checklist Before Running

- [ ] Python 3.8+ installed (`python3 --version`)
- [ ] pip package manager available
- [ ] Three CSV files in `data_input/` directory
- [ ] At least 2 GB free disk space
- [ ] At least 4 GB free RAM
- [ ] Script has execute permissions (`chmod +x run_complete_analysis.sh`)

---

## 🎯 What Makes This Different?

### Traditional Approach:
```bash
pip install dependencies
python validate.py
python extract_features.py
python augment_data.py
python train_model.py
python evaluate.py
python predict.py
python generate_report.py
# ... 7+ separate commands
```

### Our Approach:
```bash
./run_complete_analysis.sh
# Done! Everything automated.
```

---

## 🚀 Next Steps After Analysis

### 1. Review Your Results
- Check the PDF report for detailed analysis
- Verify quality scores match expectations
- Review modal parameter comparisons

### 2. Use Trained Models for New Predictions
```bash
# Use trained models on new structures
./run_ml.sh predict models/nn_model_*.h5
```

### 3. Compare Different Approaches
```bash
# See how ML compares to traditional methods
./run_ml.sh compare models/nn_model_*.h5
```

### 4. Integrate into Your Workflow
- Use the prediction API in your scripts
- Set up automated monitoring
- Create custom reports

---

## 💡 Tips for Best Results

### Data Collection Tips:
1. Use consistent sensor placement across all states
2. Record at least 5-10 seconds of data
3. Ensure good sensor mounting (affects quality)
4. Use appropriate excitation (hammer impact, shaker, ambient)
5. Minimize electrical noise

### Analysis Tips:
1. First run on sample data to understand the system
2. Always review the validation report
3. Compare results across multiple models
4. Keep trained models for future reference
5. Document your sensor setup

### Reporting Tips:
1. Include the PDF in your engineering reports
2. Share prediction_results.json for detailed metrics
3. Keep logs for quality assurance
4. Compare results over time for trending

---

## 📚 Additional Resources

- **Full Documentation:** See `START_HERE.md`
- **Installation Help:** See `INSTALLATION.md`
- **Troubleshooting:** See `TROUBLESHOOTING.md`
- **Project Status:** See `PROJECT_STATUS.md`
- **Real Data Guide:** See `REAL_DATA_WORKFLOW.md`

---

## 🎉 Success!

When you see:
```
✓ All done! 🎉
```

You have:
- ✅ Validated data quality
- ✅ Trained ML models
- ✅ Generated quality predictions
- ✅ Created comprehensive reports

**Your PDF report is ready in:** `output/reports/analysis_report_*.pdf`

---

*One command. Complete analysis. Professional reports.* 🚀
