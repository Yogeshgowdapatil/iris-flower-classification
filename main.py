"""
Iris Flower Classification - Main Entry Point
This script loads the iris dataset, trains multiple models, and evaluates their performance.
"""

import os
import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib


def load_data():
    """Load the Iris dataset"""
    print("Loading Iris dataset...")
    iris = datasets.load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.DataFrame(iris.target, columns=['target'])
    
    # Save dataset to data directory
    os.makedirs('data', exist_ok=True)
    X.to_csv('data/iris_features.csv', index=False)
    y.to_csv('data/iris_targets.csv', index=False)
    
    return X, y.values.ravel(), iris.target_names


def explore_data(X, y, target_names):
    """Basic data exploration and visualization"""
    print(f"Dataset shape: {X.shape}")
    print(f"Feature names: {list(X.columns)}")
    print(f"Target classes: {target_names}")
    print(f"Class distribution: {np.bincount(y)}")
    
    # Create visualizations
    os.makedirs('visuals', exist_ok=True)
    
    # Pairplot
    df_combined = X.copy()
    df_combined['species'] = [target_names[i] for i in y]
    
    plt.figure(figsize=(12, 8))
    sns.pairplot(df_combined, hue='species', markers=["o", "s", "D"])
    plt.savefig('visuals/pairplot.png')
    plt.close()
    
    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(X.corr(), annot=True, cmap='coolwarm', center=0)
    plt.title('Feature Correlation Heatmap')
    plt.savefig('visuals/correlation_heatmap.png')
    plt.close()
    
    print("Visualizations saved in visuals/ directory")


def train_models(X_train, X_test, y_train, y_test):
    """Train multiple classification models"""
    print("Training multiple models...")
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=3)
    }
    
    # Train and evaluate models
    results = {}
    os.makedirs('models', exist_ok=True)
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }
        
        # Save model
        joblib.dump(model, f'models/{name.lower().replace(" ", "_")}_model.pkl')
        
        print(f"{name} Accuracy: {accuracy:.4f}")
        print(f"Classification Report for {name}:")
        print(classification_report(y_test, y_pred))
        print("-" * 50)
    
    return results


def visualize_results(results, y_test, target_names):
    """Create visualizations of model results"""
    print("Creating result visualizations...")
    
    # Model comparison
    accuracies = [results[model]['accuracy'] for model in results]
    model_names = list(results.keys())
    
    plt.figure(figsize=(12, 6))
    bars = plt.bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'lightcoral', 'gold', 'plum'])
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.1)
    
    # Add accuracy values on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom')
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('visuals/model_comparison.png')
    plt.close()
    
    # Confusion matrices for best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_predictions = results[best_model_name]['predictions']
    
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(y_test, best_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix - {best_model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('visuals/confusion_matrix_best_model.png')
    plt.close()
    
    print(f"Best model: {best_model_name} with accuracy: {results[best_model_name]['accuracy']:.4f}")


def main():
    """Main execution function"""
    print("🌸 Starting Iris Flower Classification Project")
    print("=" * 50)
    
    # Load data
    X, y, target_names = load_data()
    
    # Explore data
    explore_data(X, y, target_names)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, 'models/scaler.pkl')
    
    # Train models
    results = train_models(X_train_scaled, X_test_scaled, y_train, y_test)
    
    # Visualize results
    visualize_results(results, y_test, target_names)
    
    print("\n🎉 Project completed successfully!")
    print("Check the following directories:")
    print("- data/: Dataset files")
    print("- models/: Trained model files")
    print("- visuals/: Generated plots and visualizations")


if __name__ == "__main__":
    main()
