"""
Optional transfer-learning trainer for custom labeled animal skin image datasets.

Expected directory structure:
    datasets/skin/
        demodicosis/
            img1.jpg
            img2.jpg
        ringworm/
            ...
        healthy/
            ...

Run with:
    python train_skin_model.py --data-dir datasets/skin --epochs 10
"""

import argparse
import json
import os


def main():
    parser = argparse.ArgumentParser(description='Fine-tune EfficientNetV2-S on custom animal skin images.')
    parser.add_argument('--data-dir', required=True, help='Folder containing one subfolder per skin disease class.')
    parser.add_argument('--output-dir', default='models/skin/custom', help='Output directory for weights and labels.')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=3e-4)
    args = parser.parse_args()

    import timm
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import datasets, transforms as T

    if not os.path.isdir(args.data_dir):
        raise SystemExit(f'Dataset folder not found: {args.data_dir}')

    train_tf = T.Compose([
        T.Resize((256, 256)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_ds = datasets.ImageFolder(args.data_dir, transform=train_tf)
    n_classes = len(full_ds.classes)
    if n_classes < 2:
        raise SystemExit('Need at least 2 class folders inside --data-dir.')

    val_size = max(1, int(0.2 * len(full_ds)))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = timm.create_model('tf_efficientnetv2_s.in21k_ft_in1k', pretrained=True, num_classes=n_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, 'custom_skin_model.pt')

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                preds = model(x).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        val_acc = correct / max(1, total)
        print(f'Epoch {epoch}/{args.epochs} | loss={running_loss / len(train_loader):.4f} | val_acc={val_acc:.3f}')

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({'model_state_dict': model.state_dict(), 'classes': full_ds.classes}, ckpt_path)

    with open(os.path.join(args.output_dir, 'labels.json'), 'w', encoding='utf-8') as f:
        json.dump({'classes': full_ds.classes, 'best_val_acc': round(best_acc, 4)}, f, indent=2)

    print(f'Saved best model ({best_acc * 100:.1f}% val acc) to {ckpt_path}')


if __name__ == '__main__':
    main()
