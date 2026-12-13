"""Inference for a trusted homework artifact. Never load an untrusted pickle."""
import argparse
import json
import pickle
import warnings
from importlib.metadata import version
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

FEATURE_COLUMNS = ('year', 'km_driven', 'fuel', 'seller_type', 'transmission', 'owner',
                   'mileage', 'engine', 'max_power', 'seats')
NUMERIC_COLUMNS = ('year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats')
UNIT_COLUMNS = ('mileage', 'engine', 'max_power')
CATEGORY_COLUMNS = ('fuel', 'seller_type', 'transmission', 'owner')

class RawFeatureCleaner(TransformerMixin, BaseEstimator):
    """Stateless unit removal; learned imputation stays in the downstream pipeline."""
    @staticmethod
    def _validate_frame(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('Expected a pandas DataFrame with named columns')
        if not X.columns.is_unique:
            raise ValueError('Duplicate column names are not supported')
        missing = [c for c in FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f'Missing required feature columns: {missing}')
        if X.empty:
            raise ValueError('At least one input row is required')

    def fit(self, X, y=None):
        self._validate_frame(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, 'feature_names_in_')
        self._validate_frame(X)
        result = X.loc[:, list(FEATURE_COLUMNS)].copy(deep=True)
        for column in UNIT_COLUMNS:
            result[column] = result[column].astype('string').str.split().str[0]
        for column in NUMERIC_COLUMNS:
            result[column] = pd.to_numeric(result[column], errors='coerce').astype(float)
        if np.isinf(result.loc[:, list(NUMERIC_COLUMNS)].to_numpy()).any():
            raise ValueError('Infinite numeric features are not supported')
        for column in CATEGORY_COLUMNS:
            result[column] = result[column].astype(object)
            result[column] = result[column].where(result[column].notna(), np.nan)
        return result

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, 'feature_names_in_')
        return np.asarray(FEATURE_COLUMNS, dtype=object)

def load_model(path=None):
    """Load only a trusted local artifact produced by the project notebook."""
    path = Path(path) if path is not None else Path(__file__).with_name('model.pickle')
    with path.open('rb') as stream:
        artifact = pickle.load(stream)
    if not isinstance(artifact, dict) or artifact.get('artifact_version') != 1:
        raise ValueError('Unsupported model artifact format')
    if not callable(getattr(artifact.get('pipeline'), 'predict', None)):
        raise ValueError('Artifact has no prediction pipeline')
    for package, expected in artifact['library_versions'].items():
        actual = version(package)
        if actual != expected:
            warnings.warn(f'{package}: expected {expected}, installed {actual}; use requirements.txt',
                          RuntimeWarning, stacklevel=2)
    return artifact

def predict_prices(frame, artifact=None):
    artifact = load_model() if artifact is None else artifact
    predictions = np.asarray(artifact['pipeline'].predict(frame), dtype=float)
    if predictions.shape != (len(frame),) or not np.isfinite(predictions).all():
        raise ValueError('Model returned invalid predictions')
    return pd.Series(predictions, index=frame.index, name='predicted_selling_price')

def main():
    parser = argparse.ArgumentParser(description='Predict car prices from CSV')
    parser.add_argument('input', type=Path)
    parser.add_argument('--model', type=Path, default=Path(__file__).with_name('model.pickle'))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    predictions = predict_prices(pd.read_csv(args.input), load_model(args.model))
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='') as stream:
            predictions.to_csv(stream, index=False)
    else:
        print(json.dumps(predictions.tolist(), ensure_ascii=False))

if __name__ == '__main__':
    main()
