#!/usr/bin/env bash
set -euo pipefail

################################################################################
# COMPLETE ML REPAIR QUALITY ANALYSIS PIPELINE
# One command to do everything: install, validate, train, evaluate, and report
#
# Usage: ./run_complete_analysis.sh
#
# This script will:
#   1. Check and install dependencies
#   2. Validate your input data
#   3. Train ML models with data augmentation
#   4. Evaluate model performance
#   5. Generate predictions
#   6. Create comprehensive Typst report
################################################################################

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
BOLD='\033[1m'
NC='\033[0m' # No Color

# Configuration
DATA_INPUT_DIR="data_input"
OUTPUT_DIR="output"
MODELS_DIR="models"
REPORTS_DIR="output/reports"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
REPORT_NAME="analysis_report_${TIMESTAMP}"

################################################################################
# Helper Functions
################################################################################

print_header() {
    echo -e "\n${BLUE}${BOLD}╔════════════════════════════════════════════════════════════════╗${NC}"
    printf "${BLUE}${BOLD}║${NC} %-62s ${BLUE}${BOLD}║${NC}\n" "$1"
    echo -e "${BLUE}${BOLD}╚════════════════════════════════════════════════════════════════╝${NC}\n"
}

print_step() {
    echo -e "${CYAN}${BOLD}▶ $1${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
    exit 1
}

print_info() {
    echo -e "${BLUE}ℹ $1${NC}"
}

check_command() {
    if command -v "$1" &> /dev/null; then
        print_success "$1 is available"
        return 0
    else
        print_warning "$1 is not available"
        return 1
    fi
}

################################################################################
# Step 0: Initial Setup
################################################################################

print_header "ML-BASED STRUCTURAL REPAIR QUALITY ANALYZER"
echo -e "${BOLD}Complete Pipeline Automation${NC}"
echo -e "Started: $(date '+%Y-%m-%d %H:%M:%S')\n"

# Create necessary directories
print_step "Creating directory structure..."
mkdir -p "$DATA_INPUT_DIR" "$OUTPUT_DIR" "$MODELS_DIR" "$REPORTS_DIR"
print_success "Directories ready"

################################################################################
# Step 1: Check Dependencies
################################################################################

print_header "Step 1: Checking Dependencies"

print_step "Checking Python..."
if ! check_command python3; then
    print_error "Python 3 is required. Please install Python 3.8 or higher."
fi
PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
print_info "Python version: $PYTHON_VERSION"

print_step "Checking pip..."
if ! check_command pip; then
    if ! check_command pip3; then
        print_error "pip is required. Please install pip."
    fi
fi

print_step "Checking required Python packages..."
MISSING_PACKAGES=0

python3 -c "import numpy" 2>/dev/null || { print_warning "numpy not installed"; MISSING_PACKAGES=1; }
python3 -c "import pandas" 2>/dev/null || { print_warning "pandas not installed"; MISSING_PACKAGES=1; }
python3 -c "import scipy" 2>/dev/null || { print_warning "scipy not installed"; MISSING_PACKAGES=1; }
python3 -c "import sklearn" 2>/dev/null || { print_warning "scikit-learn not installed"; MISSING_PACKAGES=1; }
python3 -c "import xgboost" 2>/dev/null || { print_warning "xgboost not installed"; MISSING_PACKAGES=1; }

if [ $MISSING_PACKAGES -eq 1 ]; then
    print_step "Installing missing packages..."
    pip install -r requirements.txt || print_error "Failed to install dependencies"
    print_success "All packages installed"
else
    print_success "All required packages are installed"
fi

# Check optional packages
print_step "Checking optional packages..."
if python3 -c "import tensorflow" 2>/dev/null; then
    print_success "TensorFlow available (Neural Networks enabled)"
    USE_NN=1
else
    print_warning "TensorFlow not available (will use Random Forest and XGBoost only)"
    USE_NN=0
fi

if check_command typst; then
    USE_TYPST=1
else
    print_warning "Typst not installed (will generate Markdown report instead)"
    print_info "Install Typst from: https://github.com/typst/typst/releases"
    USE_TYPST=0
fi

################################################################################
# Step 2: Check Input Data
################################################################################

print_header "Step 2: Validating Input Data"

print_step "Looking for CSV files in data_input/..."

# Check for CSV files
ORIGINAL_CSV=""
DAMAGED_CSV=""
REPAIRED_CSV=""

if [ -f "$DATA_INPUT_DIR/original.csv" ]; then
    ORIGINAL_CSV="$DATA_INPUT_DIR/original.csv"
elif [ -f "../python123/sample_data/original.csv" ]; then
    ORIGINAL_CSV="../python123/sample_data/original.csv"
    print_info "Using sample data from ../python123/sample_data/"
fi

if [ -f "$DATA_INPUT_DIR/damaged.csv" ]; then
    DAMAGED_CSV="$DATA_INPUT_DIR/damaged.csv"
elif [ -f "../python123/sample_data/damaged.csv" ]; then
    DAMAGED_CSV="../python123/sample_data/damaged.csv"
fi

if [ -f "$DATA_INPUT_DIR/repaired.csv" ]; then
    REPAIRED_CSV="$DATA_INPUT_DIR/repaired.csv"
elif [ -f "../python123/sample_data/repaired.csv" ]; then
    REPAIRED_CSV="../python123/sample_data/repaired.csv"
fi

if [ -z "$ORIGINAL_CSV" ] || [ -z "$DAMAGED_CSV" ] || [ -z "$REPAIRED_CSV" ]; then
    print_error "Missing required CSV files in data_input/
    
Required files:
  - data_input/original.csv  (original structure state)
  - data_input/damaged.csv   (damaged structure state)
  - data_input/repaired.csv  (repaired structure state)
  
Please place your CSV files in the data_input/ directory and run again."
fi

print_success "Found all required CSV files"
print_info "  Original: $ORIGINAL_CSV"
print_info "  Damaged:  $DAMAGED_CSV"
print_info "  Repaired: $REPAIRED_CSV"

# Validate data quality
print_step "Validating data quality..."
python3 validate_data.py --original "$ORIGINAL_CSV" --damaged "$DAMAGED_CSV" --repaired "$REPAIRED_CSV" > "$OUTPUT_DIR/validation_report.txt" 2>&1 || {
    print_warning "Data validation completed with warnings (see output/validation_report.txt)"
}
print_success "Data validation complete"

################################################################################
# Step 3: Train Models
################################################################################

print_header "Step 3: Training ML Models"

print_step "Extracting features and augmenting data..."
print_info "Generating 1000 synthetic samples for robust training..."

# Determine which models to train
if [ $USE_NN -eq 1 ]; then
    MODEL_TYPE="all"
    print_info "Training: Neural Network, Random Forest, XGBoost"
else
    MODEL_TYPE="rf,xgb"
    print_info "Training: Random Forest, XGBoost"
fi

# Train models
print_step "Training models (this may take 5-10 minutes)..."
python3 train.py \
    --model all \
    --augment \
    --n-samples 1000 \
    --original "$ORIGINAL_CSV" \
    --damaged "$DAMAGED_CSV" \
    --repaired "$REPAIRED_CSV" \
    > "$OUTPUT_DIR/training_log.txt" 2>&1 || print_error "Training failed (see output/training_log.txt)"

print_success "Model training complete"

# Find trained models
TRAINED_MODELS=$(ls models/*.pkl models/*.h5 2>/dev/null | head -n 3)
print_info "Trained models:"
for model in $TRAINED_MODELS; do
    echo "    - $(basename $model)"
done

################################################################################
# Step 4: Evaluate Models
################################################################################

print_header "Step 4: Evaluating Model Performance"

# Evaluate each trained model
for model_path in $TRAINED_MODELS; do
    model_name=$(basename "$model_path")
    print_step "Evaluating $model_name..."
    
    python3 evaluate.py --model-path "$model_path" > "$OUTPUT_DIR/eval_${model_name}.txt" 2>&1
    print_success "Evaluation complete for $model_name"
done

################################################################################
# Step 5: Generate Predictions
################################################################################

print_header "Step 5: Making Predictions"

# Use the best model (prefer NN, then XGBoost, then RF)
BEST_MODEL=$(ls models/nn_model_*.h5 2>/dev/null | head -n 1)
if [ -z "$BEST_MODEL" ]; then
    BEST_MODEL=$(ls models/xgb_model_*.pkl 2>/dev/null | head -n 1)
fi
if [ -z "$BEST_MODEL" ]; then
    BEST_MODEL=$(ls models/rf_model_*.pkl 2>/dev/null | head -n 1)
fi

print_step "Using model: $(basename $BEST_MODEL)"

python3 predict.py \
    --model "$BEST_MODEL" \
    --original "$ORIGINAL_CSV" \
    --damaged "$DAMAGED_CSV" \
    --repaired "$REPAIRED_CSV" \
    --output "$OUTPUT_DIR/prediction_results.json" \
    > "$OUTPUT_DIR/prediction_log.txt" 2>&1

print_success "Predictions generated"

################################################################################
# Step 6: Generate Comparison Report
################################################################################

print_header "Step 6: Comparing ML vs Traditional Approach"

print_step "Running traditional physics-based analysis..."
python3 compare.py --ml-model "$BEST_MODEL" > "$OUTPUT_DIR/comparison_results.txt" 2>&1
print_success "Comparison complete"

################################################################################
# Step 7: Generate Comprehensive Report
################################################################################

print_header "Step 7: Generating Comprehensive Report"

print_step "Compiling results into report..."

# Generate JSON reports for processing
python3 report_generator.py \
    --results "$OUTPUT_DIR/prediction_results.json" \
    --type prediction \
    --format json \
    --output-dir "$REPORTS_DIR" > /dev/null 2>&1

# Generate Markdown report
python3 report_generator.py \
    --results "$OUTPUT_DIR/prediction_results.json" \
    --type prediction \
    --format markdown \
    --output-dir "$REPORTS_DIR" > /dev/null 2>&1

MARKDOWN_REPORT=$(ls -t "$REPORTS_DIR"/prediction_report_*.md | head -n 1)
print_success "Markdown report generated: $(basename $MARKDOWN_REPORT)"

# Generate Typst report if available
if [ $USE_TYPST -eq 1 ]; then
    print_step "Generating Typst report..."
    python3 generate_typst_report.py \
        --output "$REPORTS_DIR/${REPORT_NAME}.typ" \
        > /dev/null 2>&1 || print_warning "Typst report generation had issues"
    
    # Compile to PDF
    if [ -f "$REPORTS_DIR/${REPORT_NAME}.typ" ]; then
        print_step "Compiling Typst to PDF..."
        cd "$REPORTS_DIR"
        typst compile "${REPORT_NAME}.typ" || print_warning "PDF compilation failed"
        cd "$SCRIPT_DIR"
        
        if [ -f "$REPORTS_DIR/${REPORT_NAME}.pdf" ]; then
            print_success "PDF report generated: $REPORTS_DIR/${REPORT_NAME}.pdf"
        fi
    fi
fi

################################################################################
# Final Summary
################################################################################

print_header "Analysis Complete!"

echo -e "${BOLD}Results Summary:${NC}\n"

# Extract key metrics from prediction results
if [ -f "$OUTPUT_DIR/prediction_results.json" ]; then
    OVERALL_SCORE=$(python3 -c "import json; print(f\"{json.load(open('$OUTPUT_DIR/prediction_results.json'))['overall_score']:.4f}\")" 2>/dev/null || echo "N/A")
    INTERPRETATION=$(python3 -c "import json; print(json.load(open('$OUTPUT_DIR/prediction_results.json'))['interpretation'])" 2>/dev/null || echo "N/A")
    
    echo -e "${BOLD}Quality Score:${NC} $OVERALL_SCORE"
    echo -e "${BOLD}Interpretation:${NC} $INTERPRETATION"
    echo
fi

echo -e "${BOLD}Generated Files:${NC}"
echo "  📊 Predictions:     $OUTPUT_DIR/prediction_results.json"
echo "  📈 Training Log:    $OUTPUT_DIR/training_log.txt"
echo "  ✓  Validation:      $OUTPUT_DIR/validation_report.txt"
echo "  📄 Markdown Report: $MARKDOWN_REPORT"
if [ $USE_TYPST -eq 1 ] && [ -f "$REPORTS_DIR/${REPORT_NAME}.pdf" ]; then
    echo -e "  ${GREEN}📑 PDF Report:      $REPORTS_DIR/${REPORT_NAME}.pdf${NC}"
fi
echo

echo -e "${BOLD}Trained Models:${NC}"
ls -lh models/*.pkl models/*.h5 2>/dev/null | awk '{print "  "$9" ("$5")"}'
echo

echo -e "${BOLD}Next Steps:${NC}"
echo "  1. Review the generated reports in output/reports/"
echo "  2. Check prediction_results.json for detailed metrics"
echo "  3. Use trained models for new predictions with predict.py"
echo "  4. Compare different models with compare.py"
echo

if [ $USE_TYPST -eq 1 ] && [ -f "$REPORTS_DIR/${REPORT_NAME}.pdf" ]; then
    echo -e "${GREEN}${BOLD}✓ Open your PDF report:${NC}"
    echo -e "  ${CYAN}$REPORTS_DIR/${REPORT_NAME}.pdf${NC}"
else
    echo -e "${GREEN}${BOLD}✓ View your report:${NC}"
    echo -e "  ${CYAN}$MARKDOWN_REPORT${NC}"
fi

echo
echo -e "${BOLD}Finished:${NC} $(date '+%Y-%m-%d %H:%M:%S')"
echo

print_success "All done! 🎉"
