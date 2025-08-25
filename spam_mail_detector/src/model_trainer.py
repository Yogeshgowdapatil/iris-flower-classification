import os
import pickle
from typing import Dict, Any, Tuple
from dataclasses import dataclass

import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import classification_report, accuracy_score


@dataclass
class ModelResult:
    name: str
    model: Any
    train_accuracy: float
    val_accuracy: float
    cv_scores: list
    best_params: dict = None


class ModelTrainer:
    """
    Trains multiple ML models for spam detection and compares their performance.
    """
    
    def __init__(self):
        self.models = {}
        self.results = {}
        self.best_model_name = None
        self.best_model = None
    
    def _get_model_configs(self) -> Dict[str, Dict]:
        """
        Returns configuration for different ML models.
        """
        return {
            'naive_bayes': {
                'model': MultinomialNB(),
                'params': {
                    'alpha': [0.1, 0.5, 1.0, 2.0]
                }
            },
            'logistic_regression': {
                'model': LogisticRegression(random_state=42, max_iter=1000),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear']
                }
            },
            'svm': {
                'model': SVC(random_state=42, probability=True),
                'params': {
                    'C': [0.1, 1.0, 10.0],
                    'kernel': ['linear', 'rbf'],
                    'gamma': ['scale', 'auto']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=42, n_jobs=-1),
                'params': {
                    'n_estimators': [100, 200],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5]
                }
            }
        }
    
    def train_single_model(self, X_train, y_train, X_val, y_val, 
                          model_name: str, use_grid_search: bool = True) -> ModelResult:
        """
        Train a single model with optional hyperparameter tuning.
        """
        configs = self._get_model_configs()
        if model_name not in configs:
            raise ValueError(f"Model {model_name} not supported. Available: {list(configs.keys())}")
        
        config = configs[model_name]
        model = config['model']
        
        print(f"\nTraining {model_name}...")
        
        if use_grid_search and config['params']:
            # Use GridSearchCV for hyperparameter tuning
            grid_search = GridSearchCV(
                model, config['params'], 
                cv=5, scoring='f1', n_jobs=-1, verbose=1
            )
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            print(f"Best parameters for {model_name}: {best_params}")
        else:
            # Train with default parameters
            best_model = model
            best_model.fit(X_train, y_train)
            best_params = {}
        
        # Calculate accuracies
        train_accuracy = accuracy_score(y_train, best_model.predict(X_train))
        val_accuracy = accuracy_score(y_val, best_model.predict(X_val))
        
        # Cross-validation scores
        cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1')
        
        print(f"{model_name} - Train Accuracy: {train_accuracy:.4f}, Val Accuracy: {val_accuracy:.4f}")
        print(f"{model_name} - CV F1 Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        result = ModelResult(
            name=model_name,
            model=best_model,
            train_accuracy=train_accuracy,
            val_accuracy=val_accuracy,
            cv_scores=cv_scores.tolist(),
            best_params=best_params
        )
        
        self.models[model_name] = best_model
        self.results[model_name] = result
        
        return result
    
    def train_all_models(self, X_train, y_train, X_val, y_val, 
                        use_grid_search: bool = True) -> Dict[str, ModelResult]:
        """
        Train all available models and return results.
        """
        model_names = list(self._get_model_configs().keys())
        
        print("Training multiple models for spam detection...")
        print("=" * 50)
        
        for model_name in model_names:
            try:
                self.train_single_model(X_train, y_train, X_val, y_val, 
                                      model_name, use_grid_search)
            except Exception as e:
                print(f"Error training {model_name}: {e}")
        
        # Find best model based on validation accuracy
        if self.results:
            best_model_name = max(self.results.keys(), 
                                key=lambda x: self.results[x].val_accuracy)
            self.best_model_name = best_model_name
            self.best_model = self.models[best_model_name]
            
            print("\n" + "=" * 50)
            print(f"Best model: {best_model_name} (Val Accuracy: {self.results[best_model_name].val_accuracy:.4f})")
        
        return self.results
    
    def get_model_summary(self) -> pd.DataFrame:
        """
        Return a summary DataFrame of all trained models.
        """
        if not self.results:
            return pd.DataFrame()
        
        summary_data = []
        for name, result in self.results.items():
            summary_data.append({
                'Model': name,
                'Train Accuracy': result.train_accuracy,
                'Val Accuracy': result.val_accuracy,
                'CV F1 Mean': sum(result.cv_scores) / len(result.cv_scores),
                'CV F1 Std': pd.Series(result.cv_scores).std(),
                'Best Params': str(result.best_params) if result.best_params else 'Default'
            })
        
        return pd.DataFrame(summary_data).sort_values('Val Accuracy', ascending=False)
    
    def save_best_model(self, filepath: str = "models/best_spam_model.pkl"):
        """
        Save the best performing model to disk.
        """
        if self.best_model is None:
            raise ValueError("No models trained yet. Call train_all_models() first.")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'performance': self.results[self.best_model_name]
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"Saved best model ({self.best_model_name}) to {filepath}")
        return filepath
    
    def save_all_models(self, models_dir: str = "models"):
        """
        Save all trained models to disk.
        """
        if not self.models:
            raise ValueError("No models trained yet.")
        
        os.makedirs(models_dir, exist_ok=True)
        
        for name, model in self.models.items():
            filepath = os.path.join(models_dir, f"{name}_model.pkl")
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            print(f"Saved {name} model to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str):
        """
        Load a saved model from disk.
        """
        with open(filepath, 'rb') as f:
            return pickle.load(f)
