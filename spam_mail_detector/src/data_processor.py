import os
import re
import zipfile
from dataclasses import dataclass
from typing import Tuple, Optional

import pandas as pd
from sklearn.model_selection import train_test_split


SMS_SPAM_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"


@dataclass
class DatasetSplits:
    X_train: pd.Series
    X_val: pd.Series
    y_train: pd.Series
    y_val: pd.Series


class DataProcessor:
    def __init__(self, data_dir: str = "data"):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)

    def _basic_clean(self, text: str) -> str:
        text = text.lower()
        text = re.sub(r"http[s]?://\S+", " URL ", text)
        text = re.sub(r"\d+", " NUM ", text)
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def download_sms_spam_dataset(self, force: bool = False) -> str:
        """
        Downloads the SMS Spam Collection dataset into data/ and returns the CSV path.
        """
        csv_path = os.path.join(self.data_dir, "sms_spam.csv")
        if os.path.exists(csv_path) and not force:
            return csv_path

        zip_path = os.path.join(self.data_dir, "smsspamcollection.zip")
        # Use pandas read_csv with URL directly if possible, else fallback to curl via os.system.
        try:
            import requests
            r = requests.get(SMS_SPAM_URL, timeout=30)
            r.raise_for_status()
            with open(zip_path, "wb") as f:
                f.write(r.content)
        except Exception:
            # Fallback to system curl if requests not available
            os.system(f"curl -L {SMS_SPAM_URL} -o {zip_path}")

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.data_dir)

        raw_path = os.path.join(self.data_dir, "SMSSpamCollection")
        df = pd.read_csv(raw_path, sep='\t', header=None, names=['label', 'text'])
        df['label'] = df['label'].map({'ham': 0, 'spam': 1}).astype(int)
        df.to_csv(csv_path, index=False)
        return csv_path

    def load_dataset(self, csv_path: Optional[str] = None) -> pd.DataFrame:
        if csv_path is None:
            csv_path = os.path.join(self.data_dir, "sms_spam.csv")
            if not os.path.exists(csv_path):
                raise FileNotFoundError("Dataset not found. Run download_sms_spam_dataset() first or provide csv_path.")
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['text', 'label'])
        df['text_clean'] = df['text'].astype(str).apply(self._basic_clean)
        return df

    def train_val_split(self, df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> DatasetSplits:
        X = df['text_clean']
        y = df['label']
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        return DatasetSplits(X_train, X_val, y_train, y_val)

