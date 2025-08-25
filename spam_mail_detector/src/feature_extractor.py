import os
import pickle
from typing import Tuple, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Text feature extraction using TF-IDF or Bag of Words.
    """
    
    def __init__(self, method: str = "tfidf", max_features: int = 10000, 
                 ngram_range: Tuple[int, int] = (1, 2), min_df: int = 2):
        """
        Initialize feature extractor.
        
        Args:
            method: 'tfidf' or 'bow' (bag of words)
            max_features: Maximum number of features to extract
            ngram_range: Range of n-grams to consider (1,1) for unigrams, (1,2) for unigrams + bigrams
            min_df: Minimum document frequency for terms
        """
        self.method = method.lower()
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.vectorizer = None
        
        if self.method not in ["tfidf", "bow"]:
            raise ValueError("Method must be 'tfidf' or 'bow'")
    
    def fit(self, texts: pd.Series, y=None):
        """Fit the vectorizer on training texts."""
        if self.method == "tfidf":
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=self.min_df,
                stop_words='english',
                lowercase=True,
                strip_accents='ascii'
            )
        else:  # bow
            self.vectorizer = CountVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=self.min_df,
                stop_words='english',
                lowercase=True,
                strip_accents='ascii'
            )
        
        self.vectorizer.fit(texts)
        return self
    
    def transform(self, texts: pd.Series):
        """Transform texts to feature vectors."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts: pd.Series, y=None):
        """Fit vectorizer and transform texts in one step."""
        return self.fit(texts).transform(texts)
    
    def get_feature_names(self):
        """Get feature names from the fitted vectorizer."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        # Handle different sklearn versions
        if hasattr(self.vectorizer, 'get_feature_names_out'):
            return self.vectorizer.get_feature_names_out()
        else:
            return self.vectorizer.get_feature_names()
    
    def save(self, filepath: str):
        """Save the fitted vectorizer to disk."""
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, filepath: str):
        """Load a fitted vectorizer from disk."""
        with open(filepath, 'rb') as f:
            return pickle.load(f)


class TextFeatureEngineer:
    """
    Higher-level class for text feature engineering with multiple extractors.
    """
    
    def __init__(self):
        self.extractors = {}
        self.best_extractor_name = None
    
    def fit_multiple_extractors(self, X_train: pd.Series, y_train: pd.Series = None) -> dict:
        """
        Fit multiple feature extractors and return them.
        
        Returns:
            Dictionary of fitted extractors
        """
        extractor_configs = {
            'tfidf_unigram': {'method': 'tfidf', 'ngram_range': (1, 1), 'max_features': 5000},
            'tfidf_bigram': {'method': 'tfidf', 'ngram_range': (1, 2), 'max_features': 10000},
            'bow_unigram': {'method': 'bow', 'ngram_range': (1, 1), 'max_features': 5000},
            'bow_bigram': {'method': 'bow', 'ngram_range': (1, 2), 'max_features': 10000},
        }
        
        for name, config in extractor_configs.items():
            print(f"Fitting {name} extractor...")
            extractor = FeatureExtractor(**config)
            extractor.fit(X_train)
            self.extractors[name] = extractor
        
        return self.extractors
    
    def transform_with_extractor(self, texts: pd.Series, extractor_name: str):
        """Transform texts using a specific extractor."""
        if extractor_name not in self.extractors:
            raise ValueError(f"Extractor {extractor_name} not fitted.")
        
        return self.extractors[extractor_name].transform(texts)
    
    def get_extractor(self, name: str) -> FeatureExtractor:
        """Get a specific fitted extractor."""
        if name not in self.extractors:
            raise ValueError(f"Extractor {name} not found.")
        return self.extractors[name]
    
    def save_all_extractors(self, models_dir: str = "models"):
        """Save all fitted extractors to disk."""
        os.makedirs(models_dir, exist_ok=True)
        
        for name, extractor in self.extractors.items():
            filepath = os.path.join(models_dir, f"extractor_{name}.pkl")
            extractor.save(filepath)
            print(f"Saved {name} extractor to {filepath}")
