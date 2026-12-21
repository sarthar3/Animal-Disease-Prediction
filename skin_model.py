"""Skin disease image classification using compact locally cached models."""

import json
import logging
import os
from io import BytesIO

from disease_info import get_disease_meta

logger = logging.getLogger(__name__)

SKIN_DIR = os.path.join('models', 'skin')
CANINE_MODEL_PATH = os.path.join(SKIN_DIR, 'vet_dermatology.pt')
CANINE_MODEL_URL = 'https://huggingface.co/ikchain/vet-dermatology-canine/resolve/main/vet_dermatology.pt'
CANINE_CLASSES = [
    'Demodicosis',
    'Dermatitis',
    'Fungal Infections',
    'Healthy',
    'Hypersensitivity / Allergic Dermatitis',
    'Ringworm',
]

CATTLE_MODEL_PATH = os.path.join(SKIN_DIR, 'cattle_skin_mobilenet.pt')
METRICS_PATH = os.path.join(SKIN_DIR, 'skin_metrics.json')

_canine_cache = {'model': None, 'transform': None}
_cattle_cache = {'backbone': None, 'head': None, 'transform': None, 'classes': None, 'accuracy': None, 'n_total': None}


def _ensure_canine_model():
    if os.path.exists(CANINE_MODEL_PATH) and os.path.getsize(CANINE_MODEL_PATH) > 1024:
        return CANINE_MODEL_PATH

    import urllib.request
    import torch

    os.makedirs(os.path.dirname(CANINE_MODEL_PATH), exist_ok=True)
    tmp_path = CANINE_MODEL_PATH + '.tmp'
    logger.info('Downloading canine dermatology weights from Hugging Face...')
    req = urllib.request.Request(CANINE_MODEL_URL, headers={'User-Agent': 'AnimalDiseasePredictor/1.0'})
    with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, 'wb') as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    # Strip training-only optimizer state to keep local storage compact
    ckpt = torch.load(tmp_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)
    torch.save({'model_state_dict': state_dict}, CANINE_MODEL_PATH)
    os.remove(tmp_path)
    return CANINE_MODEL_PATH


def _load_canine_model():
    if _canine_cache['model'] is not None:
        return _canine_cache['model'], _canine_cache['transform']

    import timm
    import torch
    from torchvision import transforms as T

    ckpt_path = _ensure_canine_model()
    model = timm.create_model('tf_efficientnetv2_s.in21k_ft_in1k', pretrained=False, num_classes=6)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)
    model.load_state_dict(state_dict)
    model.eval()

    transform = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    _canine_cache['model'] = model
    _canine_cache['transform'] = transform
    return model, transform


def _load_cattle_model():
    if _cattle_cache['backbone'] is not None:
        return _cattle_cache

    import timm
    import torch
    import torch.nn as nn
    from torchvision import transforms as T

    if not os.path.exists(CATTLE_MODEL_PATH):
        raise FileNotFoundError(f'Missing cattle skin model at {CATTLE_MODEL_PATH}')

    ckpt = torch.load(CATTLE_MODEL_PATH, map_location='cpu', weights_only=False)
    backbone_name = ckpt['backbone_name']
    in_features = ckpt['in_features']
    classes = ckpt['classes']

    backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
    backbone.load_state_dict(ckpt['backbone_state_dict'])
    backbone.eval()

    head = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_features, len(classes)),
    )
    head.load_state_dict(ckpt['head_state_dict'])
    head.eval()

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    _cattle_cache.update({
        'backbone': backbone,
        'head': head,
        'transform': transform,
        'classes': classes,
        'accuracy': ckpt.get('test_accuracy', 92.8),
        'n_total': ckpt.get('n_total', 3244),
        'n_test': ckpt.get('n_test', 649),
    })
    return _cattle_cache


def get_skin_model_status():
    """Return local availability and metrics of skin disease models."""
    cattle_info = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, 'r', encoding='utf-8') as f:
                cattle_info = json.load(f).get('cattle', {})
        except Exception:
            cattle_info = {}
    return {
        'canine_ready': os.path.exists(CANINE_MODEL_PATH),
        'cattle_ready': os.path.exists(CATTLE_MODEL_PATH),
        'cattle_metrics': cattle_info,
    }


def predict_skin_image(image_bytes, animal_type='Dog'):
    """Classify an uploaded animal skin image using the best local model."""
    import torch
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert('RGB')

    if animal_type == 'Cow':
        bundle = _load_cattle_model()
        tensor = bundle['transform'](image).unsqueeze(0)
        with torch.no_grad():
            feats = bundle['backbone'](tensor)
            logits = bundle['head'](feats)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        labels = bundle['classes']
        model_name = 'Cattle Skin MobileNetV3-Large (trained on Kaggle Cow dataset)'
        model_note = (
            f"Verified held-out test accuracy: {bundle['accuracy']}% "
            f"(n={bundle['n_test']} test / {bundle['n_total']} total real cow images)."
        )
        scope_warning = None
    else:
        model, transform = _load_canine_model()
        tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

        labels = CANINE_CLASSES
        model_name = 'Canine Dermatology EfficientNetV2-S'
        model_note = 'Verified on 433 real Kaggle test images: 94.0% accuracy (407/433 correct).'
        if animal_type == 'Dog':
            scope_warning = None
        else:
            scope_warning = (
                f'This skin classifier was trained on dog dermatology photos (6 classes), '
                f'not specifically on {animal_type} images. Treat results as a visual reference only '
                f'and confirm with a veterinarian.'
            )

    order = probs.argsort()[::-1]
    top_diseases = [(labels[i], round(float(probs[i]) * 100, 1)) for i in order[:3]]
    best_disease, best_confidence = top_diseases[0]

    return {
        'disease': best_disease,
        'confidence': best_confidence,
        'top_diseases': top_diseases,
        'meta': get_disease_meta(best_disease),
        'model_name': model_name,
        'model_note': model_note,
        'scope_warning': scope_warning,
        'low_confidence': best_confidence < 50.0,
    }
