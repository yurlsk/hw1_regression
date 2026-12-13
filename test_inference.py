"""Fresh-process tests for the serialized model and its input contract."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from inference import FEATURE_COLUMNS, RawFeatureCleaner, load_model, predict_prices
ROOT = Path(__file__).resolve().parent

class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = load_model(ROOT / 'model.pickle')
        cls.example = pd.read_csv(ROOT / 'examples' / 'cars.csv')
        cls.expected = np.asarray(json.loads((ROOT / 'examples' / 'expected_predictions.json').read_text()))
    def test_roundtrip(self):
        np.testing.assert_allclose(predict_prices(self.example, self.artifact), self.expected, rtol=1e-10, atol=1e-6)
    def test_immutable_input_and_index(self):
        frame = self.example.copy(deep=True)
        frame.index = [f'car-{i}' for i in range(len(frame))]
        before = frame.copy(deep=True)
        result = predict_prices(frame, self.artifact)
        pd.testing.assert_frame_equal(frame, before)
        self.assertTrue(result.index.equals(frame.index))
    def test_numeric_input(self):
        cleaner = self.artifact['pipeline'].named_steps['cleaner']
        numeric = cleaner.transform(self.example)
        np.testing.assert_allclose(predict_prices(numeric, self.artifact), self.expected, rtol=1e-10, atol=1e-6)
        pd.testing.assert_frame_equal(cleaner.transform(numeric), numeric)
    def test_missing_and_unknown_values(self):
        frame = pd.DataFrame([{c: np.nan for c in FEATURE_COLUMNS}])
        frame['fuel'] = 'UNSEEN_FUEL'
        frame['seats'] = 99
        self.assertTrue(np.isfinite(predict_prices(frame, self.artifact)).all())
    def test_ignored_columns_and_order(self):
        frame = self.example.assign(selling_price=-999, name='ignored', torque='ignored')
        np.testing.assert_allclose(predict_prices(frame, self.artifact), self.expected)
        np.testing.assert_allclose(predict_prices(frame.loc[:, frame.columns[::-1]], self.artifact), self.expected)
    def test_missing_column(self):
        with self.assertRaisesRegex(ValueError, 'Missing required'):
            predict_prices(self.example.drop(columns='engine'), self.artifact)
    def test_invalid_input(self):
        cleaner = RawFeatureCleaner()
        with self.assertRaises(TypeError):
            cleaner.fit(np.zeros((1, 10)))
        with self.assertRaises(ValueError):
            predict_prices(self.example.iloc[:0], self.artifact)
        with self.assertRaises(ValueError):
            cleaner.fit(pd.concat([self.example, self.example[['year']]], axis=1))
        frame = self.example.copy()
        frame['km_driven'] = np.inf
        with self.assertRaisesRegex(ValueError, 'Infinite'):
            predict_prices(frame, self.artifact)

if __name__ == '__main__':
    unittest.main(verbosity=2)
