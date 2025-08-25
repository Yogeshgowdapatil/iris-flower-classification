import os
import pickle
import re
from typing import Union, List, Dict, Tuple

import pandas as pd
import numpy as np


class SpamPredictor:
    """
    End-to-end prediction pipeline for spam detection.
    """
    
    def __init__(self):
        self.model = None
        self.feature_extractor = None
        self.model_name = None
        self.is_loaded = False
    
    def _preprocess_text(self, text: str) -> str:
        """
        Apply the same preprocessing used during training.
        """
        text = str(text).lower()
        text = re.sub(r"http[s]?://\\S+", " URL ", text)
        text = re.sub(r"\\d+", " NUM ", text)
        text = re.sub(r"[^a-z\\s]", " ", text)
        text = re.sub(r"\\s+", " ", text).strip()
        return text
    
    def load_model(self, model_path: str, extractor_path: str):
        """
        Load a trained model and its feature extractor.
        
        Args:
            model_path: Path to the saved model file
            extractor_path: Path to the saved feature extractor
        """
        try:
            # Load model
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            if isinstance(model_data, dict):
                self.model = model_data['model']
                self.model_name = model_data.get('model_name', 'Unknown')
            else:
                self.model = model_data
                self.model_name = 'Loaded Model'
            
            # Load feature extractor
            with open(extractor_path, 'rb') as f:
                self.feature_extractor = pickle.load(f)
            
            self.is_loaded = True
            print(f"Successfully loaded {self.model_name} and feature extractor.")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            self.is_loaded = False
    
    def predict(self, message: str) -> Dict[str, Union[str, float]]:
        """
        Predict if a single message is spam or ham.
        
        Args:
            message: Text message to classify
            
        Returns:
            Dictionary with prediction result and confidence
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Preprocess the message
        cleaned_message = self._preprocess_text(message)
        
        # Extract features
        message_series = pd.Series([cleaned_message])
        features = self.feature_extractor.transform(message_series)
        
        # Make prediction
        prediction = self.model.predict(features)[0]
        prediction_label = "Spam" if prediction == 1 else "Ham"
        
        # Get confidence if available
        confidence = None
        if hasattr(self.model, 'predict_proba'):
            probabilities = self.model.predict_proba(features)[0]
            confidence = max(probabilities)
        
        result = {
            'message': message,
            'prediction': prediction_label,
            'prediction_numeric': int(prediction),
            'confidence': confidence
        }
        
        return result
    
    def predict_batch(self, messages: List[str]) -> List[Dict[str, Union[str, float]]]:
        """
        Predict spam/ham for multiple messages.
        
        Args:
            messages: List of text messages to classify
            
        Returns:
            List of prediction dictionaries
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        results = []
        for message in messages:
            try:
                result = self.predict(message)
                results.append(result)
            except Exception as e:
                print(f"Error predicting message: {e}")
                results.append({
                    'message': message,
                    'prediction': 'Error',
                    'prediction_numeric': -1,
                    'confidence': None
                })
        
        return results
    
    def predict_dataframe(self, df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
        """
        Add predictions to a DataFrame.
        
        Args:
            df: DataFrame containing messages
            text_column: Name of the column containing text messages
            
        Returns:
            DataFrame with added prediction columns
        """
        if not self.is_loaded:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in DataFrame.")
        
        # Make predictions for all messages
        messages = df[text_column].tolist()
        predictions = self.predict_batch(messages)
        
        # Add prediction columns to DataFrame
        df_copy = df.copy()
        df_copy['predicted_label'] = [p['prediction'] for p in predictions]
        df_copy['predicted_numeric'] = [p['prediction_numeric'] for p in predictions]
        df_copy['confidence'] = [p['confidence'] for p in predictions]
        
        return df_copy
    
    def interactive_demo(self):
        """
        Interactive demo for testing the spam detector.
        """
        if not self.is_loaded:
            print("Model not loaded. Please load a model first.")
            return
        
        print(f"\\nSpam Detection Demo - {self.model_name}")
        print("=" * 50)
        print("Enter messages to check if they're spam or ham.")
        print("Type 'quit' to exit.")
        print("-" * 50)
        
        while True:
            try:
                message = input("\\nEnter message: ").strip()
                
                if message.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                
                if not message:
                    print("Please enter a message.")
                    continue
                
                # Make prediction
                result = self.predict(message)
                
                print(f"\\nMessage: {message}")
                print(f"Prediction: {result['prediction']}")
                if result['confidence'] is not None:
                    print(f"Confidence: {result['confidence']:.4f}")
                
                # Color coding for terminal output
                if result['prediction'] == 'Spam':
                    print("🚨 This message appears to be SPAM!")
                else:
                    print("✅ This message appears to be legitimate (HAM).")
                    
            except KeyboardInterrupt:
                print("\\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")


def create_quick_predictor(model_path: str, extractor_path: str) -> SpamPredictor:
    """
    Convenience function to quickly create and load a predictor.
    """
    predictor = SpamPredictor()
    predictor.load_model(model_path, extractor_path)
    return predictor


def batch_predict_from_file(csv_path: str, model_path: str, extractor_path: str,
                           text_column: str = 'text', output_path: str = None) -> pd.DataFrame:
    """
    Convenience function to predict on a CSV file and optionally save results.
    """
    # Load data
    df = pd.read_csv(csv_path)
    
    # Create predictor
    predictor = create_quick_predictor(model_path, extractor_path)
    
    # Make predictions
    results_df = predictor.predict_dataframe(df, text_column)
    
    # Save results if output path provided
    if output_path:
        results_df.to_csv(output_path, index=False)
        print(f"Results saved to {output_path}")
    
    return results_df
