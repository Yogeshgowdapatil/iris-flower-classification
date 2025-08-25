# Spam Detection System

An ML-based spam detection system capable of accurately identifying spam messages in text communications.

## Features

- **Multiple ML Models**: Implements and compares Naive Bayes, SVM, Random Forest, and Logistic Regression
- **Advanced Text Processing**: Uses TF-IDF, Bag of Words, and text preprocessing techniques
- **Comprehensive Evaluation**: Provides detailed metrics including precision, recall, F1-score, and confusion matrices
- **Visual Analysis**: Includes data visualization and model performance comparison
- **Easy-to-use Pipeline**: Simple interface for making predictions on new messages

## Project Structure

```
spam_mail_detector/
├── data/                   # Dataset files
├── models/                 # Trained model files
├── notebooks/             # Jupyter notebooks for analysis
├── src/                   # Source code modules
│   ├── data_processor.py  # Data loading and preprocessing
│   ├── feature_extractor.py # Text feature extraction
│   ├── model_trainer.py   # ML model training
│   ├── evaluator.py       # Model evaluation
│   └── predictor.py       # Prediction pipeline
├── main.py               # Main demonstration script
└── requirements.txt      # Project dependencies
```

## Installation

1. Clone this repository
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Quick Start
```bash
python main.py
```

### Custom Predictions
```python
from src.predictor import SpamPredictor

predictor = SpamPredictor()
predictor.load_model('models/best_model.joblib')

# Predict single message
result = predictor.predict("Congratulations! You've won $1000! Click here now!")
print(f"Prediction: {result}")
```

## Model Performance

The system achieves high accuracy in spam detection through:
- Advanced text preprocessing and cleaning
- Multiple feature extraction techniques
- Ensemble of different ML algorithms
- Proper handling of imbalanced datasets

## Dataset

This project is designed to work with the SMS Spam Collection dataset, but can be adapted for any spam/ham text classification task.
