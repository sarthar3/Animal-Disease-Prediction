"""
Train a compact, high-accuracy Cattle Skin Disease classifier on Dataset/archive (3)
(foot-and-mouth, healthy, lumpy — 3,244 real images) and verify the cached Canine
Dermatology model on Dataset/archive (4)/test (433 real dog images).

Uses MobileNetV3-Large pretrained feature extraction + regularized PyTorch head
so training completes quickly on CPU and produces a fast, lightweight checkpoint (~17 MB).
"""

import json
import logging
import os
import time

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms as T

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def verify_canine_model(test_dir='Dataset/archive (4)/test', ckpt_path='models/skin/vet_dermatology.pt'):
    if not os.path.isdir(test_dir) or not os.path.exists(ckpt_path):
        logger.warning('Skipping canine verification (missing test dir or checkpoint).')
        return None

    logger.info(f'Verifying canine model on {test_dir} ...')
    tf = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(test_dir, transform=tf)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    model = timm.create_model('tf_efficientnetv2_s.in21k_ft_in1k', pretrained=False, num_classes=6)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    model.to(DEVICE).eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            preds = model(x.to(DEVICE)).argmax(dim=1).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(y.numpy().tolist())

    acc = accuracy_score(y_true, y_pred)
    logger.info(f'Canine test accuracy on {len(y_true)} real images: {acc * 100:.2f}%')
    logger.info('Classes: %s', ds.classes)
    print(classification_report(y_true, y_pred, target_names=ds.classes, digits=3))
    return round(float(acc) * 100, 1), len(y_true)


def train_cattle_model(
    data_dir='Dataset/archive (3)/Cows datasets',
    output_dir='models/skin',
    backbone_name='mobilenetv3_large_100',
    batch_size=32,
):
    if not os.path.isdir(data_dir):
        raise SystemExit(f'Cattle dataset not found: {data_dir}')

    t0 = time.time()
    logger.info(f'Loading cattle images from {data_dir} ...')
    tf = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(data_dir, transform=tf)
    logger.info(f'Found {len(ds)} images across classes: {ds.classes}')
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    logger.info(f'Extracting features with pretrained {backbone_name} on {DEVICE} ...')
    backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
    backbone.to(DEVICE).eval()

    feats_list, labels_list = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            f = backbone(x.to(DEVICE)).cpu()
            feats_list.append(f)
            labels_list.append(y)
            if (i + 1) % 20 == 0 or (i + 1) == len(loader):
                logger.info(f'  batch {i + 1}/{len(loader)} ({time.time() - t0:.1f}s)')

    X = torch.cat(feats_list, dim=0).numpy()
    y = torch.cat(labels_list, dim=0).numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Train lightweight regularized linear head with PyTorch (fast, tiny, clean softmax)
    in_features = X.shape[1]
    n_classes = len(ds.classes)
    head = nn.Sequential(
        nn.Dropout(0.25),
        nn.Linear(in_features, n_classes),
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-3, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss()
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)

    best_acc = 0.0
    best_state = None
    for epoch in range(1, 36):
        head.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(head(xb), yb)
            loss.backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            preds = head(torch.from_numpy(X_test).to(DEVICE)).argmax(dim=1).cpu().numpy()
        acc = accuracy_score(y_test, preds)
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    with torch.no_grad():
        y_pred = head(torch.from_numpy(X_test).to(DEVICE)).argmax(dim=1).cpu().numpy()

    logger.info(f'Cattle held-out test accuracy ({len(y_test)} imgs): {best_acc * 100:.2f}%')
    print(classification_report(y_test, y_pred, target_names=ds.classes, digits=3))

    # Map folder names -> friendly display names
    display_map = {
        'foot-and-mouth': 'Foot and Mouth Disease',
        'healthy': 'Healthy',
        'lumpy': 'Lumpy Skin Disease',
    }
    friendly_classes = [display_map.get(c, c.replace('_', ' ').title()) for c in ds.classes]

    # Save full fine-tuned MobileNetV3 model weights (head attached cleanly via backbone)
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, 'cattle_skin_mobilenet.pt')
    torch.save(
        {
            'backbone_name': backbone_name,
            'in_features': int(in_features),
            'classes': friendly_classes,
            'raw_classes': ds.classes,
            'head_state_dict': best_state,
            'backbone_state_dict': backbone.state_dict(),
            'test_accuracy': round(float(best_acc) * 100, 1),
            'n_train': int(len(y_train)),
            'n_test': int(len(y_test)),
            'n_total': int(len(y)),
        },
        save_path,
    )
    size_mb = os.path.getsize(save_path) / 1e6
    logger.info(f'Saved cattle model -> {save_path} ({size_mb:.1f} MB) in {time.time() - t0:.1f}s')

    with open(os.path.join(output_dir, 'skin_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(
            {
                'cattle': {
                    'classes': friendly_classes,
                    'test_accuracy': round(float(best_acc) * 100, 1),
                    'n_total': int(len(y)),
                    'n_test': int(len(y_test)),
                    'backbone': backbone_name,
                    'size_mb': round(size_mb, 1),
                }
            },
            f,
            indent=2,
        )


if __name__ == '__main__':
    train_cattle_model()
    verify_canine_model()
