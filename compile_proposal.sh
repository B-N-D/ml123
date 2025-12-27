#!/usr/bin/env bash
# Compile the Typst proposal to PDF

set -euo pipefail

echo "Compiling project proposal..."

if ! command -v typst &> /dev/null; then
    echo "ERROR: Typst is not installed!"
    echo ""
    echo "To install Typst:"
    echo "  Linux:   curl -fsSL https://typst.app/install.sh | sh"
    echo "  macOS:   brew install typst"
    echo "  Windows: winget install --id Typst.Typst"
    echo ""
    echo "Or download from: https://github.com/typst/typst/releases"
    exit 1
fi

echo "Compiling proposal.typ..."
typst compile proposal.typ

if [ -f "proposal.pdf" ]; then
    echo "✓ Successfully compiled to proposal.pdf"
    echo ""
    echo "To view the PDF:"
    echo "  Linux:   xdg-open proposal.pdf"
    echo "  macOS:   open proposal.pdf"
    echo "  Windows: start proposal.pdf"
else
    echo "✗ Compilation failed!"
    exit 1
fi
