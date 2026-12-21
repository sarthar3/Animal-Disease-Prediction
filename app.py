import base64
import logging
import os
import pickle
from io import BytesIO

import numpy as np
from flask import Flask, flash, redirect, render_template, request, url_for

from disease_info import (
    ANIMAL_TYPES,
    BREEDS,
    SYMPTOMS,
    get_disease_meta,
    get_species_diseases,
)
from preprocess import preprocess_input
from skin_model import get_skin_model_status, predict_skin_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'animal-disease-prediction-secret')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB max image upload

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
URGENCY_RANK = {'Routine': 1, 'Moderate': 2, 'High': 3, 'Urgent': 4}

MODEL_PATH = 'models/data_model.pkl'
try:
    if not os.path.exists(MODEL_PATH):
        from train_model import train_and_save_model
        train_and_save_model(regenerate=True)

    import joblib
    model_data = joblib.load(MODEL_PATH)
    model = model_data['model']
    feature_names = model_data['feature_names']
    label_encoder = model_data['label_encoder']
    encoders = model_data['encoders']
    model_meta = {
        'accuracy': model_data.get('accuracy'),
        'real_subset_accuracy': model_data.get('real_subset_accuracy'),
        'n_real_samples': model_data.get('n_real_samples', 0),
        'n_samples': model_data.get('n_samples'),
        'n_diseases': model_data.get('n_diseases'),
        'data_source': model_data.get('data_source', 'Local dataset'),
    }
    logger.info(
        f"Symptom model loaded ({model_meta['n_diseases']} diseases, "
        f"held-out acc: {model_meta['accuracy']}%)"
    )
except Exception as e:
    logger.error(f"Error loading symptom model: {e}")
    model = None
    feature_names = []
    label_encoder = None
    encoders = {}
    model_meta = {}


def _symptom_col(name):
    return f"symptom_{name.lower().replace(' ', '_').replace('/', '_')}"


def _allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _make_preview_data_uri(image_bytes):
    """Resize uploaded image to a compact JPEG data URI for display on results."""
    from PIL import Image, ImageOps

    img = Image.open(BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert('RGB')
    img.thumbnail((560, 560))
    buf = BytesIO()
    img.save(buf, format='JPEG', quality=85)
    encoded = base64.b64encode(buf.getvalue()).decode('ascii')
    return f"data:image/jpeg;base64,{encoded}"


def _predict_from_symptoms(data, selected_symptoms):
    """Run species-filtered symptom prediction."""
    if model is None:
        raise RuntimeError('Symptom model is not available.')

    sample = dict(data)
    selected_set = set(selected_symptoms)
    for symptom in SYMPTOMS:
        sample[_symptom_col(symptom)] = 1 if symptom in selected_set else 0

    processed_input = preprocess_input(sample, feature_names, encoders)
    raw_proba = model.predict_proba(processed_input)[0]
    classes = list(label_encoder.classes_)

    valid_diseases = set(get_species_diseases(data['animal_type']))
    species_indices = [i for i, cls in enumerate(classes) if cls in valid_diseases]
    if not species_indices:
        species_indices = list(range(len(classes)))

    species_probs = np.array([raw_proba[i] for i in species_indices], dtype=float)
    total = species_probs.sum()
    if total > 0:
        species_probs = species_probs / total

    order = np.argsort(species_probs)[::-1]
    top_diseases = [
        (classes[species_indices[idx]], round(float(species_probs[idx]) * 100, 1))
        for idx in order[:3]
    ]
    best_disease, best_confidence = top_diseases[0]

    return {
        'disease': best_disease,
        'confidence': best_confidence,
        'top_diseases': top_diseases,
        'meta': get_disease_meta(best_disease),
        'model_accuracy': model_meta.get('accuracy'),
        'n_diseases': model_meta.get('n_diseases'),
        'n_samples': model_meta.get('n_samples'),
        'data_source': model_meta.get('data_source'),
        'real_subset_accuracy': model_meta.get('real_subset_accuracy'),
        'n_real_samples': model_meta.get('n_real_samples', 0),
        'low_confidence': best_confidence < 45.0,
    }


def _build_combined_summary(symptom_result, skin_result):
    """Combine findings when both symptoms and a skin photo are supplied."""
    sym_urg = symptom_result['meta']['urgency']
    skin_urg = skin_result['meta']['urgency']
    overall_urgency = sym_urg if URGENCY_RANK.get(sym_urg, 2) >= URGENCY_RANK.get(skin_urg, 2) else skin_urg

    sym_cat = symptom_result['meta']['category'].lower()
    skin_name = skin_result['disease']
    sym_name = symptom_result['disease']

    if skin_name == 'Healthy':
        headline = f'Visual check looks healthy; symptom analysis points to {sym_name}.'
        detail = (
            'The uploaded skin photo did not show obvious surface lesions, suggesting '
            'the reported symptoms may relate to an internal, respiratory, or systemic condition.'
        )
    elif 'skin' in sym_cat:
        headline = f'Both assessments highlight possible skin-related conditions.'
        detail = (
            f'Symptom profile favors {sym_name} ({symptom_result["confidence"]}%) while '
            f'visual screening favors {skin_name} ({skin_result["confidence"]}%). '
            'Share both findings and the photo with a veterinarian for confirmation.'
        )
    else:
        headline = f'Separate internal and skin findings detected.'
        detail = (
            f'Symptoms most closely match {sym_name} ({symptom_result["confidence"]}%), '
            f'while the skin photo resembles {skin_name} ({skin_result["confidence"]}%). '
            'The animal may have a secondary skin issue or a condition with both internal and visible signs.'
        )

    return {
        'urgency': overall_urgency,
        'headline': headline,
        'detail': detail,
    }


@app.errorhandler(413)
def file_too_large(_error):
    flash('The uploaded image exceeds the 10 MB size limit. Please choose a smaller photo.', 'warning')
    return redirect(url_for('index'))


@app.route('/')
def index():
    """Render the main assessment form."""
    return render_template(
        'index.html',
        animal_types=ANIMAL_TYPES,
        breeds_map=BREEDS,
        symptoms=SYMPTOMS,
        skin_status=get_skin_model_status(),
    )


@app.route('/predict', methods=['POST'])
def predict():
    """Run symptom analysis, skin image analysis, or both."""
    try:
        animal_type = (request.form.get('animal_type') or '').strip()
        breed = (request.form.get('breed') or '').strip() or 'Mixed / Other'
        age_raw = (request.form.get('age') or '').strip()
        gender = (request.form.get('gender') or '').strip()
        temp_raw = (request.form.get('temperature') or '').strip()

        if not animal_type or not age_raw or not gender or not temp_raw:
            flash('Please fill in animal type, age, gender, and body temperature.', 'warning')
            return redirect(url_for('index'))

        try:
            age = float(age_raw)
            temperature = float(temp_raw)
            if age < 0:
                raise ValueError('Age cannot be negative')
        except ValueError:
            flash('Age and temperature must be valid numbers (age cannot be negative).', 'warning')
            return redirect(url_for('index'))

        selected_symptoms = [s for s in request.form.getlist('symptoms') if s in SYMPTOMS]

        uploaded = request.files.get('skin_image')
        image_bytes = None
        image_filename = None
        if uploaded and uploaded.filename and uploaded.filename.strip():
            image_filename = uploaded.filename.strip()
            if not _allowed_file(image_filename):
                flash('Unsupported image format. Please upload a JPG, PNG, or WEBP photo.', 'warning')
                return redirect(url_for('index'))
            raw = uploaded.read()
            if not raw:
                flash('The uploaded image file appears to be empty.', 'warning')
                return redirect(url_for('index'))
            # Validate image can actually be decoded
            try:
                from PIL import Image
                Image.open(BytesIO(raw)).verify()
            except Exception:
                flash('Could not read the uploaded image. Please try another JPG, PNG, or WEBP photo.', 'warning')
                return redirect(url_for('index'))
            image_bytes = raw

        # Flexible requirement: at least one of symptoms OR skin image must be provided
        if not selected_symptoms and image_bytes is None:
            flash(
                'Please select at least one symptom or upload a skin photo before running a prediction.',
                'warning',
            )
            return redirect(url_for('index'))

        data = {
            'animal_type': animal_type,
            'breed': breed,
            'age': age,
            'gender': gender,
            'temperature': temperature,
        }

        symptom_result = None
        skin_result = None
        image_preview = None

        if selected_symptoms:
            symptom_result = _predict_from_symptoms(data, selected_symptoms)

        if image_bytes is not None:
            image_preview = _make_preview_data_uri(image_bytes)
            skin_result = predict_skin_image(image_bytes, animal_type=animal_type)

        if symptom_result and skin_result:
            mode = 'both'
            combined_summary = _build_combined_summary(symptom_result, skin_result)
        elif skin_result:
            mode = 'image'
            combined_summary = None
        else:
            mode = 'symptoms'
            combined_summary = None

        return render_template(
            'result.html',
            mode=mode,
            symptom_result=symptom_result,
            skin_result=skin_result,
            combined_summary=combined_summary,
            image_preview=image_preview,
            image_filename=image_filename,
            animal_data=data,
            selected_symptoms=selected_symptoms,
        )

    except Exception as e:
        logger.exception(f"Error during prediction: {e}")
        flash(f'An error occurred during prediction: {str(e)}', 'danger')
        return redirect(url_for('index'))


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
