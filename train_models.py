"""
train_models.py — Trains and saves all ML models.
Can be run standalone:  python nlp/train_models.py
Or called from code:    from nlp.train_models import train_all
"""

import os, pickle
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ── Always save models relative to THIS file (nlp/models/) ───────────────────
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')

# ── Training data ─────────────────────────────────────────────────────────────

TRAINING_DATA = [
    # Infrastructure
    ("The road in front of my house is completely broken with huge potholes", "Infrastructure"),
    ("Bridge near the railway station is damaged and dangerous", "Infrastructure"),
    ("Footpath is broken and people are getting injured while walking", "Infrastructure"),
    ("Construction work has blocked the entire road for months", "Infrastructure"),
    ("Pothole on main highway caused accident", "Infrastructure"),
    ("Pavement tiles are missing making road dangerous", "Infrastructure"),
    ("Drainage system on our street is blocked causing waterlogging", "Infrastructure"),
    ("Road repair work is incomplete since 2 years", "Infrastructure"),
    ("Flyover construction debris blocking local road", "Infrastructure"),
    ("Street road has deep cracks after heavy rain", "Infrastructure"),
    # Water Supply
    ("No water supply in our area for the past 3 days", "Water Supply"),
    ("Water pipe is leaking on main road wasting thousands of litres", "Water Supply"),
    ("Drinking water is contaminated and smells bad", "Water Supply"),
    ("Water pressure is very low in morning hours", "Water Supply"),
    ("Municipal water tap not working in our colony", "Water Supply"),
    ("Borewell pump is broken and residents have no water", "Water Supply"),
    ("Water supply is irregular and not available daily", "Water Supply"),
    ("Water overflow from broken pipe is flooding the street", "Water Supply"),
    ("Sewage mixing with drinking water supply", "Water Supply"),
    ("Water tank is not cleaned for months dirty water", "Water Supply"),
    # Electricity
    ("Power outage in our area for more than 12 hours no electricity", "Electricity"),
    ("Electric wire is broken and hanging dangerously on road", "Electricity"),
    ("Electricity bill is wrong charged double the actual usage", "Electricity"),
    ("Street lights not working in entire colony very dark at night", "Electricity"),
    ("Transformer is making loud noise and sparking", "Electricity"),
    ("Frequent load shedding affecting work from home", "Electricity"),
    ("High voltage fluctuation damaging home appliances", "Electricity"),
    ("Electricity meter reading is incorrect", "Electricity"),
    ("Power supply cut without prior notice for 2 days", "Electricity"),
    ("Electric pole near school is tilted and dangerous", "Electricity"),
    # Sanitation
    ("Garbage not collected in our area for 10 days foul smell", "Sanitation"),
    ("Open garbage dump near residential area causing health issues", "Sanitation"),
    ("Dustbins are overflowing and waste is on streets", "Sanitation"),
    ("Sewage water flowing on road causing unhygienic conditions", "Sanitation"),
    ("Dead animal lying on road no one cleaning it", "Sanitation"),
    ("Public toilet is extremely dirty and unusable", "Sanitation"),
    ("Construction waste dumped illegally near park", "Sanitation"),
    ("Waste disposal trucks not coming to our locality", "Sanitation"),
    ("Manhole cover missing sewage smell everywhere", "Sanitation"),
    ("Plastic waste burning near school causing smoke pollution", "Sanitation"),
    # Transportation
    ("Bus service discontinued on our route no public transport", "Transportation"),
    ("Auto drivers charging extra fare and refusing meter", "Transportation"),
    ("Traffic signal not working at busy junction causing accidents", "Transportation"),
    ("No parking space available near hospital", "Transportation"),
    ("Bus driver was rude and drove dangerously", "Transportation"),
    ("Metro station lift not working elderly people suffering", "Transportation"),
    ("Local train is always 30 minutes late", "Transportation"),
    ("Cab driver cancelled ride multiple times", "Transportation"),
    ("Road divider missing causing wrong side driving accidents", "Transportation"),
    ("School bus is overcrowded unsafe for children", "Transportation"),
    # Healthcare
    ("Doctor at government hospital not present during duty hours", "Healthcare"),
    ("Medicine shortage at primary health centre", "Healthcare"),
    ("Ambulance did not respond to emergency call for 1 hour", "Healthcare"),
    ("Hospital staff behaved rudely with patient family", "Healthcare"),
    ("Clinic charging excess fees than government prescribed rate", "Healthcare"),
    ("No doctor available at night in government hospital", "Healthcare"),
    ("Expired medicines being given to patients at PHC", "Healthcare"),
    ("Hospital is extremely dirty unhygienic conditions", "Healthcare"),
    ("ICU equipment not working patient at risk", "Healthcare"),
    ("Nurse denied treatment without bribe", "Healthcare"),
    # Education
    ("School teacher absent for entire week students suffering", "Education"),
    ("College charging extra fees not mentioned in prospectus", "Education"),
    ("University exam result not declared after 6 months", "Education"),
    ("School building is in dangerous condition roof leaking", "Education"),
    ("Mid day meal not provided to students in government school", "Education"),
    ("Teacher physically punishing students in classroom", "Education"),
    ("Private college not following government fee regulations", "Education"),
    ("Library books not available students cannot study", "Education"),
    ("Sports equipment not provided despite payment", "Education"),
    ("Hostel food quality is very poor students falling sick", "Education"),
    # Corruption
    ("Officer demanded bribe for approving building plan", "Corruption"),
    ("Government contract awarded to relative of minister fraud", "Corruption"),
    ("Police taking money from shopkeepers weekly bribe", "Corruption"),
    ("Ration shop keeper selling subsidised rice in black market", "Corruption"),
    ("Road tender money misused poor quality construction", "Corruption"),
    ("Government servant not working without payment under table", "Corruption"),
    ("PDS dealer demanding extra money for issuing ration", "Corruption"),
    ("Municipal officer seeking money for NOC certificate", "Corruption"),
    ("Scholarship money not disbursed to eligible students fraud", "Corruption"),
    ("Land grabbing by local politician using government power", "Corruption"),
    # Law & Order
    ("Repeated theft incidents in our colony police not responding", "Law & Order"),
    ("Harassment of women on street police not taking action", "Law & Order"),
    ("Illegal gambling den operating openly near school", "Law & Order"),
    ("Drug selling happening near college area", "Law & Order"),
    ("Chain snatching incident police refusing to file FIR", "Law & Order"),
    ("Domestic violence neighbour screaming police ignoring", "Law & Order"),
    ("Robbery at ATM machine no security camera working", "Law & Order"),
    ("Car vandalism police not investigating", "Law & Order"),
    ("Loud noise party at midnight police not acting", "Law & Order"),
    ("Stalking and threatening phone calls police dismissing complaint", "Law & Order"),
    # Environment
    ("Factory releasing toxic smoke causing breathing problems", "Environment"),
    ("River near our town is heavily polluted with industrial waste", "Environment"),
    ("Illegal tree cutting destroying green cover", "Environment"),
    ("Noise pollution from construction site at midnight", "Environment"),
    ("Plastic burning causing air pollution in residential area", "Environment"),
    ("Chemical effluent from factory poisoning groundwater", "Environment"),
    ("Air quality is extremely poor due to brick kiln nearby", "Environment"),
    ("Wetland being illegally filled for construction", "Environment"),
    ("Heavy vehicles causing dust pollution on residential roads", "Environment"),
    ("Fireworks causing severe air and noise pollution", "Environment"),
    # Food Safety
    ("Restaurant serving expired food customers falling sick", "Food Safety"),
    ("Adulterated milk being sold in market no action", "Food Safety"),
    ("Street food stall using dirty water unhygienic cooking", "Food Safety"),
    ("Hotel kitchen found to have cockroaches poor hygiene", "Food Safety"),
    ("Packaged food items being sold after expiry date", "Food Safety"),
    ("Grocery shop selling adulterated spices", "Food Safety"),
    ("Canteen food at school is of very poor quality children sick", "Food Safety"),
    ("Cold storage not maintaining temperature meat spoiling", "Food Safety"),
    ("Vendor selling fake branded goods at premium price", "Food Safety"),
    ("Water bottle company selling unfiltered contaminated water", "Food Safety"),
    # Consumer
    ("Company not giving refund for defective product purchased online", "Consumer"),
    ("Service engineer not coming despite multiple complaints", "Consumer"),
    ("Mobile phone warranty claim rejected without reason", "Consumer"),
    ("Insurance company not settling valid claim delay tactics", "Consumer"),
    ("Builder not delivering flat on time no compensation", "Consumer"),
    ("Internet service provider charging for unused services", "Consumer"),
    ("Gym membership cancelled still charging monthly fees", "Consumer"),
    ("Courier company lost my important package no response", "Consumer"),
    ("Bank charged hidden fees without informing customer", "Consumer"),
    ("E-commerce company not replacing damaged product delivered", "Consumer"),
    # General
    ("I have a complaint about the service", "General"),
    ("This is not acceptable and needs to be resolved", "General"),
    ("Please look into this matter urgently", "General"),
    ("Nobody is listening to my complaint", "General"),
    ("I want to register a grievance", "General"),
]

SENTIMENT_DATA = [
    ("This is absolutely terrible and unacceptable dangerous situation urgent help needed", "Negative"),
    ("Nobody cares about this serious problem pathetic response", "Negative"),
    ("Disgusting condition needs immediate attention very angry", "Negative"),
    ("Horrible service worst experience ever completely frustrated", "Negative"),
    ("Very disappointed with the response no action taken shameful", "Negative"),
    ("Still no solution after weeks of waiting extremely frustrated urgent", "Negative"),
    ("This is a serious safety hazard please fix immediately emergency", "Negative"),
    ("Furious about the negligence dangerous situation not fixed", "Negative"),
    ("Miserable conditions people suffering no one helping critical", "Negative"),
    ("Worst situation ever completely broken damaged no response", "Negative"),
    ("The service has improved slightly better than before", "Positive"),
    ("Thank you for resolving the issue great work", "Positive"),
    ("Appreciate the quick response excellent service", "Positive"),
    ("Problem was fixed satisfied with the outcome", "Positive"),
    ("Good improvement in the area happy with results", "Positive"),
    ("Team was helpful and responsive resolved quickly", "Positive"),
    ("The situation has been addressed well done", "Positive"),
    ("Nice work by the team issue resolved", "Positive"),
    ("There is an issue with the road in our area", "Neutral"),
    ("Water supply is not available today", "Neutral"),
    ("The electricity is off since morning", "Neutral"),
    ("Requesting attention to the garbage problem", "Neutral"),
    ("The street light is not working", "Neutral"),
    ("Please look into the drainage issue", "Neutral"),
    ("Complaint regarding hospital services", "Neutral"),
    ("Informing about the pothole on the road", "Neutral"),
]

PRIORITY_DATA = [
    ("EMERGENCY dangerous collapsed building people trapped urgent help immediately life threatening", "Critical"),
    ("Fire broke out accident serious injury bleeding unconscious critical condition death", "Critical"),
    ("Explosive gas leak emergency evacuate immediately dangerous critical urgent life", "Critical"),
    ("Serious accident on highway multiple casualties emergency ambulance urgent", "Critical"),
    ("Child missing dangerous area urgent police help immediately critical", "Critical"),
    ("Very bad serious problem needs urgent attention high priority important damage", "High"),
    ("Repeated complaint no action taken dangerous road accident risk high damage", "High"),
    ("Hospital medicine shortage patients suffering urgent serious condition", "High"),
    ("Electricity wire broken dangerous sparking could cause fire serious injury", "High"),
    ("Drinking water contaminated health risk disease outbreak serious", "High"),
    ("Road has pothole needs repair problem ongoing", "Medium"),
    ("Garbage not collected for few days needs attention", "Medium"),
    ("Street light not working in one lane please fix", "Medium"),
    ("Minor water leakage on road small pipe issue", "Medium"),
    ("Bus service delayed by 20 minutes regular issue", "Medium"),
    ("Small crack in road needs repair low priority", "Low"),
    ("Request for additional dustbin in park", "Low"),
    ("Suggestion to improve park maintenance", "Low"),
    ("Minor noise from construction during day time", "Low"),
    ("Request for painting of road divider", "Low"),
]


def train_all(verbose=True):
    """Train all 3 models and save to nlp/models/. Returns True on success."""
    os.makedirs(_MODELS_DIR, exist_ok=True)

    def log(msg):
        if verbose:
            print(msg)

    # ── Category ─────────────────────────────────────────────────────────────
    log("  Training category classifier  (Logistic Regression + TF-IDF)...")
    texts_cat  = [t for t, _ in TRAINING_DATA]
    labels_cat = [l for _, l in TRAINING_DATA]
    le_cat = LabelEncoder()
    y_cat  = le_cat.fit_transform(labels_cat)
    X_tr, X_te, y_tr, y_te = train_test_split(texts_cat, y_cat, test_size=0.2, random_state=42)
    cat_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000,
                                  sublinear_tf=True, stop_words='english')),
        ('clf',   LogisticRegression(max_iter=500, C=5.0, class_weight='balanced'))
    ])
    cat_pipeline.fit(X_tr, y_tr)
    acc = (cat_pipeline.predict(X_te) == y_te).mean()
    log(f"     Accuracy: {acc:.0%}")
    _save('category_model.pkl',   cat_pipeline)
    _save('category_encoder.pkl', le_cat)

    # ── Sentiment ─────────────────────────────────────────────────────────────
    log("  Training sentiment classifier (Naive Bayes + TF-IDF)...")
    texts_sen  = [t for t, _ in SENTIMENT_DATA]
    labels_sen = [l for _, l in SENTIMENT_DATA]
    le_sen = LabelEncoder()
    y_sen  = le_sen.fit_transform(labels_sen)
    sen_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=3000, sublinear_tf=True)),
        ('clf',   MultinomialNB(alpha=0.5))
    ])
    sen_pipeline.fit(texts_sen, y_sen)
    log(f"     Classes: {list(le_sen.classes_)}")
    _save('sentiment_model.pkl',   sen_pipeline)
    _save('sentiment_encoder.pkl', le_sen)

    # ── Priority ──────────────────────────────────────────────────────────────
    log("  Training priority classifier  (Random Forest + TF-IDF)...")
    texts_pri  = [t for t, _ in PRIORITY_DATA]
    labels_pri = [l for _, l in PRIORITY_DATA]
    le_pri = LabelEncoder()
    y_pri  = le_pri.fit_transform(labels_pri)
    pri_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 3), max_features=3000, sublinear_tf=True)),
        ('clf',   RandomForestClassifier(n_estimators=100, random_state=42))
    ])
    pri_pipeline.fit(texts_pri, y_pri)
    log(f"     Classes: {list(le_pri.classes_)}")
    _save('priority_model.pkl',   pri_pipeline)
    _save('priority_encoder.pkl', le_pri)

    log("  ✅  All models saved to nlp/models/")
    return True


def _save(filename, obj):
    path = os.path.join(_MODELS_DIR, filename)
    with open(path, 'wb') as f:
        pickle.dump(obj, f)


# ── Run standalone ────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n[SCMS] Training ML models...")
    train_all(verbose=True)
    print("[SCMS] Done.\n")
