import logging
import os
import pickle
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from disease_info import (
    BREEDS,
    DISEASE_PROFILES,
    NORMAL_TEMP_RANGES,
    SYMPTOMS,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_PATH = 'models/data_model.pkl'
DATA_PATH = 'models/animal_data.csv'
REAL_CSV_PATH = 'Dataset/archive (2)/cleaned_animal_disease_prediction.csv'

# Map real Kaggle CSV disease strings -> canonical disease names in DISEASE_PROFILES
DISEASE_ALIASES = {
    # Dog
    ('Dog', 'parvovirus'): 'Canine Parvovirus',
    ('Dog', 'canine parvovirus'): 'Canine Parvovirus',
    ('Dog', 'distemper'): 'Canine Distemper',
    ('Dog', 'canine distemper'): 'Canine Distemper',
    ('Dog', 'kennel cough'): 'Kennel Cough',
    ('Dog', 'leptospirosis'): 'Leptospirosis',
    ('Dog', 'canine leptospirosis'): 'Leptospirosis',
    # Cat
    ('Cat', 'feline infectious peritonitis'): 'Feline Infectious Peritonitis',
    ('Cat', 'feline calicivirus'): 'Feline Calicivirus / URI',
    ('Cat', 'feline herpesvirus'): 'Feline Calicivirus / URI',
    ('Cat', 'upper respiratory infection'): 'Feline Calicivirus / URI',
    ('Cat', 'feline upper respiratory infection'): 'Feline Calicivirus / URI',
    ('Cat', 'feline leukemia'): 'Feline Leukemia (FeLV)',
    ('Cat', 'feline leukemia virus'): 'Feline Leukemia (FeLV)',
    ('Cat', 'fungal infection'): 'Feline Skin / Ringworm Infection',
    ('Cat', 'ringworm'): 'Feline Skin / Ringworm Infection',
    # Cow
    ('Cow', 'bovine tuberculosis'): 'Bovine Tuberculosis',
    ('Cow', 'bovine respiratory disease'): 'Bovine Respiratory Disease',
    ('Cow', 'bovine respiratory disease complex'): 'Bovine Respiratory Disease',
    ('Cow', 'bovine respiratory syncytial virus'): 'Bovine Respiratory Disease',
    ('Cow', 'mastitis'): 'Bovine Mastitis',
    ('Cow', 'bovine mastitis'): 'Bovine Mastitis',
    ('Cow', 'bovine viral diarrhea'): 'Bovine Viral Diarrhea',
    ('Cow', 'foot and mouth disease'): 'Foot and Mouth Disease',
    ('Cow', 'foot-and-mouth disease'): 'Foot and Mouth Disease',
    # Horse
    ('Horse', 'equine influenza'): 'Equine Influenza',
    ('Horse', 'equine infectious anemia'): 'Equine Infectious Anemia',
    ('Horse', 'equine herpesvirus'): 'Equine Herpesvirus / Neurologic',
    ('Horse', 'equine laminitis'): 'Equine Metabolic / Laminitis',
    ('Horse', 'equine metabolic syndrome'): 'Equine Metabolic / Laminitis',
    # Sheep
    ('Sheep', 'scrapie'): 'Scrapie',
    ('Sheep', 'scrapie disease'): 'Scrapie',
    ('Sheep', 'bluetongue'): 'Blue Tongue',
    ('Sheep', 'bluetongue virus'): 'Blue Tongue',
    ('Sheep', 'blue tongue virus'): 'Blue Tongue',
    ('Sheep', 'footrot'): 'Foot Rot',
    ('Sheep', 'foot rot'): 'Foot Rot',
    # Goat
    ('Goat', 'caprine arthritis encephalitis'): 'Caprine Arthritis Encephalitis',
    ('Goat', 'caprine arthritis encephalitis virus'): 'Caprine Arthritis Encephalitis',
    ('Goat', 'caprine viral arthritis'): 'Caprine Arthritis Encephalitis',
    ('Goat', 'caprine arthritis'): 'Caprine Arthritis Encephalitis',
    ('Goat', 'caprine pleuropneumonia'): 'Contagious Caprine Pleuropneumonia',
    ('Goat', 'caprine respiratory disease'): 'Contagious Caprine Pleuropneumonia',
    ('Goat', 'pneumonia'): 'Contagious Caprine Pleuropneumonia',
    ('Goat', 'caseous lymphadenitis'): 'Caseous Lymphadenitis',
    # Pig
    ('Pig', 'swine influenza'): 'Swine Influenza',
    ('Pig', 'swine flu'): 'Swine Influenza',
    ('Pig', 'swine erysipelas'): 'Swine Erysipelas',
    ('Pig', 'swine fever'): 'Swine Fever',
    ('Pig', 'african swine fever'): 'Swine Fever',
    ('Pig', 'porcine reproductive and respiratory syndrome'): 'PRRS (Porcine Reproductive & Respiratory Syndrome)',
    ('Pig', 'porcine respiratory disease complex'): 'PRRS (Porcine Reproductive & Respiratory Syndrome)',
    # Rabbit
    ('Rabbit', 'rabbit hemorrhagic disease'): 'Rabbit Hemorrhagic Disease',
    ('Rabbit', 'rabbit viral hemorrhagic disease'): 'Rabbit Hemorrhagic Disease',
    ('Rabbit', 'myxomatosis'): 'Myxomatosis',
    ('Rabbit', 'pasteurellosis'): 'Rabbit Pasteurellosis (Snuffles)',
    ('Rabbit', 'snuffles'): 'Rabbit Pasteurellosis (Snuffles)',
    ('Rabbit', 'respiratory infection'): 'Rabbit Pasteurellosis (Snuffles)',
    ('Rabbit', 'upper respiratory infection'): 'Rabbit Pasteurellosis (Snuffles)',
    ('Rabbit', 'ringworm'): 'Rabbit Skin / Ringworm',
}

# Map raw Kaggle CSV symptom phrases -> our standardized SYMPTOMS
SYMPTOM_TEXT_MAP = {
    'appetite loss': 'Appetite Loss',
    'loss of appetite': 'Appetite Loss',
    'reduced appetite': 'Appetite Loss',
    'vomiting': 'Vomiting',
    'diarrhea': 'Diarrhea',
    'nasal discharge': 'Nasal Discharge',
    'coughing': 'Coughing',
    'sneezing': 'Sneezing',
    'lethargy': 'Lethargy',
    'fever': 'Fever',
    'lameness': 'Lameness',
    'reduced mobility': 'Lameness',
    'weight loss': 'Weight Loss',
    'skin lesions': 'Skin Lesions / Rash',
    'eye discharge': 'Eye Discharge',
    'labored breathing': 'Difficulty Breathing',
    'swelling': 'Swelling',
    'swollen legs': 'Swelling',
    'swollen joints': 'Joint Stiffness',
}


def _symptom_col(name):
    return f"symptom_{name.lower().replace(' ', '_').replace('/', '_')}"


def _parse_temp(val, animal_type):
    if pd.isna(val):
        lo, hi = NORMAL_TEMP_RANGES.get(animal_type, (38.0, 39.2))
        return round((lo + hi) / 2.0, 1)
    m = re.search(r'-?\d+(\.\d+)?', str(val))
    return float(m.group(0)) if m else 38.5


def load_real_kaggle_rows(csv_path=REAL_CSV_PATH):
    """Parse and normalize real Kaggle veterinary records from archive (2)."""
    if not os.path.exists(csv_path):
        logger.warning(f'Real CSV not found at {csv_path}; using structured baseline only.')
        return pd.DataFrame(), 0

    df = pd.read_csv(csv_path)
    rows = []
    binary_col_map = {
        'Appetite_Loss': 'Appetite Loss',
        'Vomiting': 'Vomiting',
        'Diarrhea': 'Diarrhea',
        'Coughing': 'Coughing',
        'Labored_Breathing': 'Difficulty Breathing',
        'Lameness': 'Lameness',
        'Skin_Lesions': 'Skin Lesions / Rash',
        'Nasal_Discharge': 'Nasal Discharge',
        'Eye_Discharge': 'Eye Discharge',
    }

    for _, r in df.iterrows():
        species = str(r.get('Animal_Type', '')).strip()
        raw_dis = str(r.get('Disease_Prediction', '')).strip().lower()
        canonical = DISEASE_ALIASES.get((species, raw_dis))
        if not canonical or canonical not in DISEASE_PROFILES:
            continue

        breed = str(r.get('Breed', 'Mixed / Other')).strip()
        if breed not in BREEDS.get(species, []):
            breed = 'Mixed / Other'

        gender = str(r.get('Gender', 'Male')).strip()
        if gender not in ('Male', 'Female'):
            gender = 'Male'

        try:
            age = max(0.1, float(r.get('Age', 2.0)))
        except (TypeError, ValueError):
            age = 2.0

        temp = _parse_temp(r.get('Body_Temperature'), species)
        sample = {
            'animal_type': species,
            'breed': breed,
            'age': age,
            'gender': gender,
            'temperature': temp,
            'disease': canonical,
            'source': 'kaggle_archive_2',
        }
        for s in SYMPTOMS:
            sample[_symptom_col(s)] = 0

        for col, target in binary_col_map.items():
            if str(r.get(col, 'No')).strip().lower() == 'yes':
                sample[_symptom_col(target)] = 1

        for col in ('Symptom_1', 'Symptom_2', 'Symptom_3', 'Symptom_4'):
            txt = str(r.get(col, '')).strip().lower()
            mapped = SYMPTOM_TEXT_MAP.get(txt)
            if mapped:
                sample[_symptom_col(mapped)] = 1

        rows.append(sample)

    real_df = pd.DataFrame(rows)
    logger.info(f'Loaded {len(real_df)} matched real Kaggle rows from {csv_path}')
    return real_df, len(real_df)


def generate_structured_rows(samples_per_disease=150, seed=42):
    rng = np.random.default_rng(seed)
    genders = ['Male', 'Female']
    rows = []

    for disease, profile in DISEASE_PROFILES.items():
        animal_type = profile['species']
        breeds = BREEDS[animal_type]
        t_low, t_high = NORMAL_TEMP_RANGES[animal_type]
        t_mid = (t_low + t_high) / 2.0
        temp_shift = profile['temp_shift']
        age_low, age_high = profile['age_range']
        core_set = set(profile['core'])
        secondary_set = set(profile['secondary'])

        for _ in range(samples_per_disease):
            breed = rng.choice(breeds)
            gender = rng.choice(genders)
            age = round(float(rng.uniform(age_low, age_high) if rng.random() < 0.85 else rng.uniform(0.1, 15.0)), 1)
            temperature = round(float(rng.normal(t_mid + temp_shift, 0.55)), 1)

            sample = {
                'animal_type': animal_type,
                'breed': breed,
                'age': age,
                'gender': gender,
                'temperature': temperature,
                'disease': disease,
                'source': 'structured_profile',
            }

            present = 0
            for s in SYMPTOMS:
                p = 0.78 if s in core_set else (0.34 if s in secondary_set else 0.04)
                val = int(rng.random() < p)
                sample[_symptom_col(s)] = val
                present += val
            if present == 0 and profile['core']:
                sample[_symptom_col(rng.choice(profile['core']))] = 1
            rows.append(sample)

    return pd.DataFrame(rows)


def _encode_features(df, encoders=None, fit=False):
    X = df.drop(['disease', 'source'], axis=1, errors='ignore').copy()
    categorical_cols = ['animal_type', 'breed', 'gender']
    if fit:
        encoders = {}
    for col in categorical_cols:
        if col in X.columns:
            if fit:
                enc = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                arr = enc.fit_transform(X[[col]])
                encoders[col] = enc
            else:
                enc = encoders[col]
                arr = enc.transform(X[[col]])
            edf = pd.DataFrame(arr, columns=[f'{col}_{cat}' for cat in enc.categories_[0]], index=X.index)
            X = pd.concat([X.drop(col, axis=1), edf], axis=1)
    return X, encoders


def train_and_save_model():
    real_df, n_real = load_real_kaggle_rows()
    synth_df = generate_structured_rows(samples_per_disease=150)

    # Hold out 0 rows vs evaluate honestly on both combined split and pure real Kaggle rows
    df = pd.concat([real_df, synth_df], ignore_index=True) if n_real > 0 else synth_df
    os.makedirs('models', exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    X, encoders = _encode_features(df, fit=True)
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['disease'])
    sources = df['source'].values

    # Slight upweight for real Kaggle observations during training
    sample_weights = np.where(sources == 'kaggle_archive_2', 2.5, 1.0)

    X_train, X_test, y_train, y_test, w_train, _w_test, src_train, src_test = train_test_split(
        X, y, sample_weights, sources, test_size=0.2, random_state=42, stratify=y
    )

    rf_model = RandomForestClassifier(
        n_estimators=160,
        max_depth=18,
        min_samples_leaf=3,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train, sample_weight=w_train)

    y_pred = rf_model.predict(X_test)
    combined_acc = float(accuracy_score(y_test, y_pred))

    real_mask = src_test == 'kaggle_archive_2'
    real_acc = float(accuracy_score(y_test[real_mask], y_pred[real_mask])) if real_mask.any() else None

    logger.info(
        f'Total samples: {len(df)} ({n_real} real Kaggle + {len(synth_df)} structured baseline) '
        f'across {len(label_encoder.classes_)} diseases'
    )
    logger.info(f'Held-out combined accuracy: {combined_acc * 100:.1f}%')
    if real_acc is not None:
        logger.info(f'Held-out pure Kaggle subset accuracy (n={real_mask.sum()}): {real_acc * 100:.1f}%')

    data_source = (
        f'Merged Kaggle archive (2) ({n_real} real rows) + structured veterinary profiles'
        if n_real > 0
        else 'Clinically structured baseline profiles (disease_info.py)'
    )

    model_data = {
        'model': rf_model,
        'feature_names': X.columns.tolist(),
        'label_encoder': label_encoder,
        'encoders': encoders,
        'accuracy': round(combined_acc * 100, 1),
        'real_subset_accuracy': round(real_acc * 100, 1) if real_acc is not None else None,
        'n_real_samples': int(n_real),
        'n_samples': int(len(df)),
        'n_diseases': int(len(label_encoder.classes_)),
        'data_source': data_source,
    }

    import joblib
    joblib.dump(model_data, MODEL_PATH, compress=3)

    logger.info(f'Saved compressed symptom model -> {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)')
    return combined_acc


if __name__ == '__main__':
    train_and_save_model()
