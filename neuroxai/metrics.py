import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .core import CLASSES, ROOT


def archived_metrics(directory=ROOT / 'research'):
    directory = Path(directory)
    path = directory / 'test_predictions.csv'
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not {'label', 'predicted_class', 'filepath'}.issubset(df.columns) or df.empty:
        raise ValueError('Evaluation file is empty or lacks required columns.')
    if not df.label.isin(CLASSES).all() or not df.predicted_class.isin(CLASSES).all():
        raise ValueError('Evaluation contains unknown class labels.')
    if df.filepath.duplicated().any():
        raise ValueError('Evaluation contains duplicate image paths.')
    return {'accuracy': accuracy_score(df.label, df.predicted_class),
        'correct': int((df.label == df.predicted_class).sum()), 'total': len(df),
        'report': pd.DataFrame(classification_report(df.label, df.predicted_class,
            labels=list(CLASSES), target_names=list(CLASSES), output_dict=True, zero_division=0)).T,
        'confusion': confusion_matrix(df.label, df.predicted_class, labels=list(CLASSES)),
        'predictions': df}


def verification(directory=ROOT / 'research'):
    path = Path(directory) / 'checkpoint_verification.json'
    return json.loads(path.read_text()) if path.exists() else None
