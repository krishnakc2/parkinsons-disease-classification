# Contributing to Parkinson's Disease Classification

Thank you for your interest in contributing to this project! This document provides guidelines for contributing to the Parkinson's disease classification system.

## 🎯 Project Goals

This project aims to:
- Develop robust deep learning models for Parkinson's disease detection
- Maintain clinical-grade evaluation standards
- Ensure reproducible and ethical AI research
- Provide accessible tools for researchers and clinicians

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- PyTorch 2.8.0+
- Basic understanding of deep learning and medical AI

### Development Setup
```bash
# Fork and clone the repository
git clone https://github.com/your-username/parkinsons_multimodal.git
cd parkinsons_multimodal

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run tests to verify setup
python test_basic.py
```

## 📋 Contributing Guidelines

### Types of Contributions

1. **Bug Reports** 🐛
   - Use the bug report template
   - Include system information and error logs
   - Provide minimal reproduction steps

2. **Feature Requests** ✨
   - Use the feature request template
   - Explain the clinical or research motivation
   - Consider ethical implications

3. **Code Contributions** 💻
   - Model improvements or new architectures
   - Data pipeline enhancements
   - Performance optimizations
   - Documentation improvements

4. **Research Contributions** 🔬
   - New evaluation metrics
   - Interpretability methods
   - Validation studies
   - Dataset improvements

### Code Standards

#### Python Style
- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/)
- Use [Black](https://github.com/psf/black) for code formatting
- Maximum line length: 88 characters
- Use type hints where possible

#### Documentation
- Write clear docstrings for all functions and classes
- Include parameter types and return values
- Provide usage examples for complex functions
- Update README.md for significant changes

#### Testing
- Maintain test coverage for core functionality
- Run `python test_basic.py` before submitting
- Add tests for new features
- Ensure all tests pass on Python 3.9+

### Medical AI Standards

#### Data Handling
- **Never commit patient data** or identifiers
- Use synthetic or anonymized data for testing
- Follow HIPAA and GDPR guidelines
- Document data sources and permissions

#### Model Evaluation
- **Always use subject-level splits** to prevent data leakage
- Report balanced metrics (sensitivity, specificity)
- Include confidence intervals where possible
- Document limitations and potential biases

#### Clinical Considerations
- **Not for diagnostic use** - clearly state research purpose
- Consider demographic bias and fairness
- Validate on diverse populations when possible
- Collaborate with medical professionals

## 🔄 Development Workflow

### 1. Issue Creation
- Check existing issues first
- Use appropriate issue templates
- Add relevant labels and milestones
- Engage in discussion before implementation

### 2. Development Process
```bash
# Create feature branch
git checkout -b feature/your-feature-name

# Make changes
# ... code development ...

# Run tests and formatting
python test_basic.py
black .
flake8 .

# Commit changes
git add .
git commit -m "feat: Add your feature description"

# Push to your fork
git push origin feature/your-feature-name
```

### 3. Pull Request Process
- Use the PR template
- Link to related issues
- Include testing results
- Request review from maintainers
- Address review feedback promptly

## 🧪 Testing Requirements

### Basic Tests
```bash
# System verification
python test_basic.py

# Model architecture tests
python -c "
from src.models.baseline_models import DrawingsClassifier
model = DrawingsClassifier()
print('Model loaded successfully')
"
```

### Performance Tests
- Validate on held-out test data
- Report cross-validation results
- Include statistical significance tests
- Document hardware and timing

### Code Quality
```bash
# Formatting check
black --check .

# Linting
flake8 .

# Type checking (optional)
mypy src/
```

## 📊 Model Contribution Guidelines

### New Models
- Inherit from base classes where possible
- Include proper initialization and forward methods
- Document architecture choices and motivations
- Provide configuration YAML files

### Performance Standards
- **Minimum AUROC**: 0.75 for drawings-only models
- **Cross-validation**: Use StratifiedGroupKFold by subject
- **Reproducibility**: Fix random seeds and document hardware
- **Efficiency**: Consider inference time and memory usage

### Example Model Contribution
```python
class NewModel(nn.Module):
    """
    New model for Parkinson's classification.
    
    Args:
        backbone (str): Backbone architecture name
        num_classes (int): Number of output classes (default: 1)
        
    Returns:
        torch.Tensor: Logits for binary classification
    """
    
    def __init__(self, backbone='efficientnet_b0', num_classes=1):
        super().__init__()
        # Implementation here
        
    def forward(self, x):
        # Forward pass implementation
        return output
```

## 🚨 Important Considerations

### Ethical Guidelines
- **Research Purpose Only**: Never present as clinical tool
- **Data Privacy**: No patient information in commits
- **Bias Awareness**: Consider demographic and technical biases
- **Transparency**: Document methods and limitations clearly

### Security
- No hardcoded credentials or API keys
- Use environment variables for sensitive data
- Regular dependency updates
- Security scanning with `pip-audit`

### Performance
- Profile code for bottlenecks
- Use appropriate data types (float32 vs float64)
- Consider memory usage for large datasets
- Document computational requirements

## 📬 Getting Help

### Communication Channels
- **Issues**: For bugs and feature requests
- **Discussions**: For questions and general discussion
- **Email**: For security concerns or private matters

### Resources
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Medical AI Best Practices](https://www.nature.com/articles/s41591-020-1041-y)
- [ML Reproducibility Guidelines](https://www.nature.com/articles/s42256-020-0146-8)

## 🏆 Recognition

Contributors will be acknowledged in:
- README.md contributors section
- Release notes for significant contributions
- Academic citations for research contributions
- Annual contributor highlights

## 📄 License

By contributing, you agree that your contributions will be licensed under the MIT License with the same medical disclaimer as the project.

---

**Thank you for contributing to advancing Parkinson's disease research! 🧠💙**