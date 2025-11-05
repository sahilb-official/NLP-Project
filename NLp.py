import os
import pickle

def _load_any(paths):
    for p in paths:
        if os.path.exists(p):
            with open(p, 'rb') as f:
                return pickle.load(f)
    raise FileNotFoundError(f"File not found. Tried: {paths}")

data = _load_any(['tfidf_vectorizer.pkl', 'tfidf.pkl'])
encoder = _load_any(['label_encoder.pkl', 'encoder.pkl'])
model = _load_any(['resume_classifier.pkl', 'clf.pkl', 'classifier.pkl'])