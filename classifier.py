"""
classifier.py — Loads trained ML models and classifies complaint text.
Auto-trains models on first use if they are missing or corrupt.
"""

import os
import pickle

_BASE      = os.path.dirname(os.path.abspath(__file__))
_MODELS_DIR = os.path.join(_BASE, 'models')

_cat_model    = None
_cat_encoder  = None
_sen_model    = None
_sen_encoder  = None
_pri_model    = None
_pri_encoder  = None
_models_ready = False


# ── Keyword fallback lists ────────────────────────────────────────────────────

CATEGORY_KEYWORDS = {
    'Infrastructure': ['road','bridge','pothole','construction','pavement','drainage','sewer','crack'],
    'Water Supply':   ['water','pipe','tap','leakage','supply','drinking','flood','overflow','contamination'],
    'Electricity':    ['electricity','power','light','voltage','wire','electric','outage','transformer','meter'],
    'Sanitation':     ['garbage','waste','trash','dustbin','dirty','smell','sanitation','toilet','sewage'],
    'Transportation': ['bus','train','auto','cab','traffic','signal','parking','transport','vehicle'],
    'Healthcare':     ['hospital','clinic','doctor','medicine','health','ambulance','patient','treatment'],
    'Education':      ['school','college','university','teacher','student','fee','exam','library'],
    'Corruption':     ['bribe','corruption','fraud','scam','illegal','embezzlement','misconduct'],
    'Law & Order':    ['police','crime','theft','robbery','harassment','assault','safety','violence'],
    'Environment':    ['pollution','noise','smoke','dust','environment','chemical','toxic'],
    'Food Safety':    ['food','restaurant','adulteration','expiry','contaminated','hotel','canteen'],
    'Consumer':       ['product','service','refund','warranty','defective','delivery','overcharge'],
}

NEGATIVE_WORDS = ['bad','worst','terrible','horrible','disgusting','pathetic','useless','angry',
                  'frustrated','urgent','dangerous','critical','severe','unacceptable','broken']
POSITIVE_WORDS = ['good','great','thank','appreciate','better','satisfied','resolved','happy','excellent']
URGENT_WORDS   = ['urgent','emergency','immediately','life','death','dangerous','critical','serious',
                  'severe','accident','fire','flood','bleeding','dying','collapsed']

_PRIORITY_SCORE = {'Critical': 90.0, 'High': 65.0, 'Medium': 35.0, 'Low': 10.0}


# ── Model loader ──────────────────────────────────────────────────────────────

def _load_models():
    """Try to load .pkl files. Returns True on success."""
    global _cat_model, _cat_encoder, _sen_model, _sen_encoder
    global _pri_model, _pri_encoder, _models_ready

    files = {
        'category_model':    None,
        'category_encoder':  None,
        'sentiment_model':   None,
        'sentiment_encoder': None,
        'priority_model':    None,
        'priority_encoder':  None,
    }

    try:
        for key in files:
            path = os.path.join(_MODELS_DIR, f'{key}.pkl')
            if not os.path.exists(path):
                raise FileNotFoundError(f"Missing: {path}")
            with open(path, 'rb') as f:
                obj = pickle.load(f)
            # Quick sanity-check: pipeline must have a fitted tfidf step
            if hasattr(obj, 'named_steps') and 'tfidf' in obj.named_steps:
                tfidf = obj.named_steps['tfidf']
                if not hasattr(tfidf, 'idf_'):
                    raise ValueError(f"TF-IDF in {key}.pkl is not fitted")
            files[key] = obj

        _cat_model   = files['category_model']
        _cat_encoder = files['category_encoder']
        _sen_model   = files['sentiment_model']
        _sen_encoder = files['sentiment_encoder']
        _pri_model   = files['priority_model']
        _pri_encoder = files['priority_encoder']
        _models_ready = True
        print("✅  ML models loaded from nlp/models/")
        return True

    except Exception as e:
        _models_ready = False
        print(f"⚠️   ML models not ready ({e})")
        return False


def _ensure_models():
    """Load models; if missing/corrupt, auto-train then reload."""
    global _models_ready
    if _models_ready:
        return
    if not _load_models():
        print("🔄  Auto-training ML models (one-time setup ~10s)...")
        try:
            from nlp.train_models import train_all
        except ImportError:
            import sys
            sys.path.insert(0, os.path.dirname(_BASE))
            from nlp.train_models import train_all
        train_all(verbose=True)
        _load_models()


# Attempt to load at import time (non-fatal if missing)
_load_models()


# ── Keyword fallbacks ─────────────────────────────────────────────────────────

def _keyword_classify(text):
    t = text.lower()
    scores = {c: sum(1 for k in kws if k in t) for c, kws in CATEGORY_KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else 'General'


def _keyword_sentiment(text):
    tokens = text.lower().split()
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    urg = sum(1 for t in tokens if t in URGENT_WORDS)
    neg += urg * 2
    return 'Negative' if neg > pos else 'Positive' if pos > neg else 'Neutral'


def _keyword_priority(text, sentiment):
    tokens = text.lower().split()
    score  = 30 if sentiment == 'Negative' else 10
    score += sum(1 for t in tokens if t in URGENT_WORDS) * 15
    score += sum(1 for t in tokens if t in NEGATIVE_WORDS) * 4
    score += 10 if len(text.split()) > 100 else 5 if len(text.split()) > 50 else 0
    score  = min(score, 100.0)
    label  = 'Critical' if score >= 75 else 'High' if score >= 50 else 'Medium' if score >= 25 else 'Low'
    return round(score, 2), label


# ── Public API ────────────────────────────────────────────────────────────────

def classify_complaint(text: str) -> str:
    """Return category string using ML, auto-training if needed."""
    _ensure_models()
    if _models_ready:
        pred = _cat_model.predict([text])[0]
        return _cat_encoder.inverse_transform([pred])[0]
    return _keyword_classify(text)


def analyze_sentiment(text: str) -> str:
    """Return Positive | Negative | Neutral using ML, auto-training if needed."""
    _ensure_models()
    if _models_ready:
        pred = _sen_model.predict([text])[0]
        return _sen_encoder.inverse_transform([pred])[0]
    return _keyword_sentiment(text)


def score_priority(text: str, sentiment: str) -> tuple:
    """Return (score: float, label: str) — Critical / High / Medium / Low."""
    _ensure_models()
    if _models_ready:
        pred  = _pri_model.predict([text])[0]
        label = _pri_encoder.inverse_transform([pred])[0]
        base  = _PRIORITY_SCORE.get(label, 35.0)
        if sentiment == 'Negative':
            base = min(base + 12, 100.0)
        tokens   = text.lower().split()
        urg_hits = sum(1 for t in tokens if t in URGENT_WORDS)
        neg_hits = sum(1 for t in tokens if t in NEGATIVE_WORDS)
        base     = min(base + urg_hits * 5 + neg_hits * 2, 100.0)
        if base >= 75:   label = 'Critical'
        elif base >= 50: label = 'High'
        elif base >= 25: label = 'Medium'
        else:            label = 'Low'
        return round(base, 2), label
    return _keyword_priority(text, sentiment)
