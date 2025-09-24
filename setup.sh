#!/bin/bash

# Parkinson's Disease Classification Setup Script
# This script helps set up the development environment

set -e  # Exit on any error

echo "🧠 Parkinson's Disease Classification Setup"
echo "=========================================="
echo

# Check Python version
echo "📋 Checking Python version..."
python_version=$(python3 --version 2>&1 | grep -oP '\d+\.\d+' | head -1)
required_version="3.9"

if [[ $(echo "$python_version >= $required_version" | bc -l) -eq 1 ]]; then
    echo "✅ Python $python_version is compatible (>= $required_version required)"
else
    echo "❌ Python $python_version is not compatible. Please install Python $required_version or higher."
    exit 1
fi

# Create virtual environment
echo
echo "🐍 Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✅ Virtual environment created"
else
    echo "ℹ️  Virtual environment already exists"
fi

# Activate virtual environment
echo
echo "🔄 Activating virtual environment..."
source venv/bin/activate
echo "✅ Virtual environment activated"

# Upgrade pip
echo
echo "📦 Upgrading pip..."
python -m pip install --upgrade pip

# Install requirements
echo
echo "📥 Installing dependencies..."
if [ -f "requirements.txt" ]; then
    pip install -r requirements.txt
    echo "✅ Dependencies installed from requirements.txt"
else
    echo "❌ requirements.txt not found!"
    exit 1
fi

# Install development dependencies
echo
echo "🛠️  Installing development dependencies..."
pip install black flake8 pytest pytest-cov

# Run basic tests
echo
echo "🧪 Running basic tests..."
if python test_basic.py; then
    echo "✅ Basic tests passed!"
else
    echo "❌ Basic tests failed. Please check the setup."
    exit 1
fi

# Check if models exist
echo
echo "🤖 Checking trained models..."
if [ -f "simple_model.pth" ]; then
    echo "✅ simple_model.pth found"
else
    echo "⚠️  simple_model.pth not found - you may need to train the model"
fi

if [ -f "outputs/robust_training/best_model_fold_1.pth" ]; then
    echo "✅ best_model_fold_1.pth found"
else
    echo "⚠️  best_model_fold_1.pth not found - you may need to run robust training"
fi

# Final instructions
echo
echo "🎉 Setup completed successfully!"
echo
echo "📋 Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Run a quick demo: python demo.py"
echo "3. Train a model: python train_simple.py"
echo "4. Run comprehensive training: python train_robust.py"
echo
echo "📚 Documentation:"
echo "- README.md: Full project documentation"
echo "- CONTRIBUTING.md: How to contribute"
echo "- QUICK_SHARE_GUIDE.md: Sharing instructions"
echo
echo "⚠️  Remember: This is for research purposes only!"
echo "🩺 Not intended for clinical diagnosis or treatment."
echo