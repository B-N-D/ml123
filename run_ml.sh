#!/usr/bin/env bash
set -euo pipefail

# ML-based Repair Quality Analyzer - Quick Runner
# Usage:
#   ./run_ml.sh train           # Train all models with augmentation
#   ./run_ml.sh train-fast      # Train without augmentation (quick test)
#   ./run_ml.sh evaluate <model> # Evaluate a trained model
#   ./run_ml.sh predict <model>  # Predict on sample data
#   ./run_ml.sh compare <model>  # Compare ML vs Traditional

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

print_header() {
    echo -e "${BLUE}======================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}======================================${NC}"
}

print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_info() {
    echo -e "${YELLOW}→ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

# Parse command
CMD=${1:-help}

case "$CMD" in
    train)
        print_header "Training ML Models with Data Augmentation"
        print_info "This will train Neural Network, Random Forest, and XGBoost"
        print_info "Generating 1000 augmented samples..."
        python3 train.py --model all --augment --n-samples 1000
        print_success "Training complete! Models saved to ./models/"
        ;;
    
    train-fast)
        print_header "Quick Training (No Augmentation)"
        print_info "Training on original data only..."
        python3 train.py --model all
        print_success "Training complete!"
        ;;
    
    train-nn)
        print_header "Training Neural Network Only"
        python3 train.py --model nn --augment --n-samples 1000
        ;;
    
    train-rf)
        print_header "Training Random Forest Only"
        python3 train.py --model rf --augment --n-samples 1000
        ;;
    
    train-xgb)
        print_header "Training XGBoost Only"
        python3 train.py --model xgb --augment --n-samples 1000
        ;;
    
    evaluate)
        MODEL_PATH=${2:-}
        if [[ -z "$MODEL_PATH" ]]; then
            print_error "Usage: ./run_ml.sh evaluate <model_path>"
            exit 1
        fi
        print_header "Evaluating Model: $MODEL_PATH"
        python3 evaluate.py --model-path "$MODEL_PATH"
        ;;
    
    predict)
        MODEL_PATH=${2:-}
        if [[ -z "$MODEL_PATH" ]]; then
            print_error "Usage: ./run_ml.sh predict <model_path>"
            exit 1
        fi
        print_header "Predicting with Model: $MODEL_PATH"
        python3 predict.py \
            --model "$MODEL_PATH" \
            --original ../python123/sample_data/original.csv \
            --damaged ../python123/sample_data/damaged.csv \
            --repaired ../python123/sample_data/repaired.csv
        ;;
    
    compare)
        MODEL_PATH=${2:-}
        if [[ -z "$MODEL_PATH" ]]; then
            print_error "Usage: ./run_ml.sh compare <model_path>"
            exit 1
        fi
        print_header "Comparing ML vs Traditional"
        python3 compare.py --ml-model "$MODEL_PATH"
        ;;
    
    list-models)
        print_header "Available Models"
        if [[ -d "./models" ]]; then
            ls -lh ./models/
        else
            print_info "No models found. Run './run_ml.sh train' first."
        fi
        ;;
    
    install)
        print_header "Installing Dependencies"
        pip install -r requirements.txt
        print_success "Dependencies installed!"
        ;;
    
    clean)
        print_header "Cleaning Output Files"
        rm -rf output/* models/*
        print_success "Cleaned!"
        ;;
    
    help|*)
        cat <<EOF
${BLUE}ML-Based Structural Repair Quality Analyzer${NC}

${YELLOW}Usage:${NC}
  ./run_ml.sh <command> [arguments]

${YELLOW}Commands:${NC}
  ${GREEN}train${NC}           Train all models with data augmentation (recommended)
  ${GREEN}train-fast${NC}      Quick training without augmentation
  ${GREEN}train-nn${NC}        Train Neural Network only
  ${GREEN}train-rf${NC}        Train Random Forest only
  ${GREEN}train-xgb${NC}       Train XGBoost only
  
  ${GREEN}evaluate${NC} <model> Evaluate a trained model on test data
  ${GREEN}predict${NC} <model>  Predict repair quality on sample data
  ${GREEN}compare${NC} <model>  Compare ML predictions with traditional approach
  
  ${GREEN}list-models${NC}     List all trained models
  ${GREEN}install${NC}         Install Python dependencies
  ${GREEN}clean${NC}           Remove output files and models
  ${GREEN}help${NC}            Show this help message

${YELLOW}Examples:${NC}
  # Full training pipeline (recommended for first time)
  ./run_ml.sh install
  ./run_ml.sh train

  # Evaluate the trained neural network
  ./run_ml.sh evaluate models/nn_model_*.h5

  # Compare ML vs traditional approach
  ./run_ml.sh compare models/nn_model_*.h5

  # Quick prediction
  ./run_ml.sh predict models/rf_model_*.pkl

${YELLOW}Notes:${NC}
  - First time: Run 'install' then 'train'
  - Training with augmentation takes ~5-10 minutes
  - Models are saved to ./models/
  - Results are saved to ./output/

EOF
        ;;
esac
