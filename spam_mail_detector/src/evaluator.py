import os
from typing import Dict, Any, List, Optional

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)


class ModelEvaluator:
    """
    Comprehensive evaluation of spam detection models.
    """
    
    def __init__(self, save_plots: bool = True, plots_dir: str = "plots"):
        self.save_plots = save_plots
        self.plots_dir = plots_dir
        if save_plots:
            os.makedirs(plots_dir, exist_ok=True)
    
    def evaluate_single_model(self, model, X_test, y_test, model_name: str = "Model") -> Dict[str, float]:
        """
        Evaluate a single model and return comprehensive metrics.
        """
        # Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'specificity': self._calculate_specificity(y_test, y_pred)
        }
        
        if y_pred_proba is not None:
            metrics['auc_roc'] = roc_auc_score(y_test, y_pred_proba)
        
        print(f"\\n{model_name} Evaluation Results:")
        print("-" * 40)
        for metric, value in metrics.items():
            print(f"{metric.capitalize()}: {value:.4f}")
        
        return metrics
    
    def _calculate_specificity(self, y_true, y_pred) -> float:
        """Calculate specificity (true negative rate)."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    def plot_confusion_matrix(self, model, X_test, y_test, model_name: str = "Model", 
                             figsize: tuple = (8, 6)) -> Optional[str]:
        """
        Plot confusion matrix for a model.
        """
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if self.save_plots:
            filepath = os.path.join(self.plots_dir, f'{model_name.lower()}_confusion_matrix.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.show()
            return filepath
        else:
            plt.show()
            return None
    
    def plot_roc_curve(self, model, X_test, y_test, model_name: str = "Model",
                      figsize: tuple = (8, 6)) -> Optional[str]:
        """
        Plot ROC curve for a model.
        """
        if not hasattr(model, 'predict_proba'):
            print(f"Model {model_name} does not support probability prediction. Skipping ROC curve.")
            return None
        
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {auc:.3f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if self.save_plots:
            filepath = os.path.join(self.plots_dir, f'{model_name.lower()}_roc_curve.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.show()
            return filepath
        else:
            plt.show()
            return None
    
    def compare_models(self, models_results: Dict[str, Dict[str, float]], 
                      figsize: tuple = (12, 8)) -> Optional[str]:
        """
        Create a comparison plot of multiple models.
        """
        if not models_results:
            print("No model results to compare.")
            return None
        
        # Create DataFrame from results
        df_results = pd.DataFrame(models_results).T
        
        # Select metrics to plot
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
        available_metrics = [m for m in metrics_to_plot if m in df_results.columns]
        
        if not available_metrics:
            print("No valid metrics found for comparison.")
            return None
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.ravel()
        
        for i, metric in enumerate(available_metrics):
            if i < len(axes):
                ax = axes[i]
                df_results[metric].plot(kind='bar', ax=ax, color='skyblue', alpha=0.8)
                ax.set_title(f'{metric.capitalize()} Comparison')
                ax.set_ylabel(metric.capitalize())
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(available_metrics), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if self.save_plots:
            filepath = os.path.join(self.plots_dir, 'models_comparison.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.show()
            return filepath
        else:
            plt.show()
            return None
    
    def generate_classification_report(self, model, X_test, y_test, 
                                     model_name: str = "Model") -> str:
        """
        Generate detailed classification report.
        """
        y_pred = model.predict(X_test)
        report = classification_report(y_test, y_pred, 
                                     target_names=['Ham', 'Spam'],
                                     output_dict=False)
        
        print(f"\\n{model_name} - Detailed Classification Report:")
        print("=" * 50)
        print(report)
        
        return report
    
    def evaluate_models_comprehensive(self, models: Dict[str, Any], X_test, y_test) -> Dict[str, Dict[str, float]]:
        """
        Comprehensive evaluation of multiple models.
        """
        all_results = {}
        
        print("Comprehensive Model Evaluation")
        print("=" * 60)
        
        for model_name, model in models.items():
            try:
                # Get metrics
                metrics = self.evaluate_single_model(model, X_test, y_test, model_name)
                all_results[model_name] = metrics
                
                # Generate detailed report
                self.generate_classification_report(model, X_test, y_test, model_name)
                
                # Plot confusion matrix
                self.plot_confusion_matrix(model, X_test, y_test, model_name)
                
                # Plot ROC curve if possible
                self.plot_roc_curve(model, X_test, y_test, model_name)
                
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
        
        # Create comparison plot
        if len(all_results) > 1:
            self.compare_models(all_results)
        
        return all_results
    
    def print_summary_table(self, results: Dict[str, Dict[str, float]]):
        """
        Print a formatted summary table of model results.
        """
        if not results:
            print("No results to display.")
            return
        
        df = pd.DataFrame(results).T
        df = df.round(4)
        
        print("\\nModel Performance Summary:")
        print("=" * 80)
        print(df.to_string())
        
        # Find best model for each metric
        print("\\nBest Models by Metric:")
        print("-" * 40)
        for metric in df.columns:
            best_model = df[metric].idxmax()
            best_score = df[metric].max()
            print(f"{metric.capitalize()}: {best_model} ({best_score:.4f})")
