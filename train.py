# =====================================================================
# Name: Parsa Rajabi
# Student Number: 000946906
# CS 4732 - Machine Vision
# Project 4: Deep Learning for Classification
#
# Fine-tunes a pretrained ResNet50 with transfer learning to classify
# German traffic signs (GTSRB) into 3 new categories:
#   0 = Circles, 1 = Triangles, 2 = Blue signs
# Labels 6, 12, 14, 32, 41, and 42 are excluded per the assignment.
#
# Requirements:
#   pip install torch torchvision pandas matplotlib scikit-learn pillow kagglehub
# =====================================================================

import os
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import kagglehub

# ----------------------------- settings -----------------------------
# Downloads the GTSRB dataset from Kaggle automatically (cached after
# the first run). It contains Train/, Test/, Train.csv and Test.csv.
DATA_DIR = kagglehub.dataset_download('meowmeowmeowmeowmeow/gtsrb-german-traffic-sign')
OUT_DIR = 'results'
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# New 3-category labels (from the project description, page 3)
CATEGORIES = ['Circle', 'Triangle', 'Blue']
CIRCLES   = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 17]
TRIANGLES = [11, 13] + list(range(18, 32))     # 11, 13, 18-31
BLUES     = list(range(33, 41))                # 33-40
EXCLUDED  = [6, 12, 14, 32, 41, 42]            # signs not used

LABEL_MAP = {}
for c in CIRCLES:
    LABEL_MAP[c] = 0
for c in TRIANGLES:
    LABEL_MAP[c] = 1
for c in BLUES:
    LABEL_MAP[c] = 2

# Hyperparameter experiments: (learning rate, batch size, epochs, augmentation)
EXPERIMENTS = [
    (1e-3, 64, 3, False),
    (1e-4, 64, 3, False),
    (1e-4, 64, 3, True),
    (1e-4, 32, 3, True),
    (1e-5, 64, 3, True),
    (1e-4, 64, 5, True),
]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ----------------------------- dataset ------------------------------
class SignDataset(Dataset):
    """Loads GTSRB images and converts the 43 original labels to 3 categories."""

    def __init__(self, csv_file, transform):
        df = pd.read_csv(os.path.join(DATA_DIR, csv_file))
        df = df[~df['ClassId'].isin(EXCLUDED)]          # ignore unused signs
        self.paths = [os.path.join(DATA_DIR, p) for p in df['Path']]
        self.labels = [LABEL_MAP[c] for c in df['ClassId']]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert('RGB')
        return self.transform(img), self.labels[idx]


# ImageNet normalization expected by the pretrained ResNet50
normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])

# plain preprocessing (no augmentation)
base_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    normalize,
])

# augmentation: equivalent of MATLAB's 'RandXReflection',
# 'RandXTranslation' and 'RandYTranslation' (+/- 10% shifts)
aug_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor(),
    normalize,
])


# ------------------------------ model -------------------------------
def build_model():
    # Pretrained ResNet50; replace the final layer with 3 outputs
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(CATEGORIES))
    return model.to(DEVICE)


# --------------------------- train / test ---------------------------
def evaluate(model, loader):
    model.eval()
    correct = 0
    all_true, all_pred = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                out = model(x)
            pred = out.argmax(1).cpu()
            correct += (pred == y).sum().item()
            all_true += y.tolist()
            all_pred += pred.tolist()
    return correct / len(loader.dataset), all_true, all_pred


def train_model(lr, batch_size, epochs, augment):
    set_seed(42)
    train_ds = SignDataset('Train.csv', aug_tf if augment else base_tf)
    test_ds = SignDataset('Test.csv', base_tf)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, persistent_workers=True)
    test_ld = DataLoader(test_ds, batch_size=256, shuffle=False,
                         num_workers=8, pin_memory=True, persistent_workers=True)

    model = build_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE.type == 'cuda'))

    history = {'loss': [], 'train_acc': [], 'test_acc': []}
    for epoch in range(epochs):
        model.train()
        running_loss, correct = 0.0, 0
        for x, y in train_ld:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=(DEVICE.type == 'cuda')):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
        train_loss = running_loss / len(train_ds)
        train_acc = correct / len(train_ds)
        test_acc, y_true, y_pred = evaluate(model, test_ld)
        history['loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        print(f'  epoch {epoch + 1}/{epochs}: loss={train_loss:.4f} '
              f'train_acc={train_acc * 100:.2f}% test_acc={test_acc * 100:.2f}%',
              flush=True)
    return model, history, y_true, y_pred


# ----------------------------- figures ------------------------------
def plot_distribution():
    """Figure: number of images per category in the training and test sets."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colors = ['#d62728', '#ff7f0e', '#1f77b4']
    for ax, csv_file, title in zip(axes, ['Train.csv', 'Test.csv'],
                                   ['Training set', 'Test set']):
        df = pd.read_csv(os.path.join(DATA_DIR, csv_file))
        df = df[~df['ClassId'].isin(EXCLUDED)]
        counts = [sum(LABEL_MAP[c] == k for c in df['ClassId']) for k in range(3)]
        bars = ax.bar(CATEGORIES, counts, color=colors)
        ax.bar_label(bars, fmt='%d')
        ax.set_title(f'{title} ({sum(counts)} images)')
        ax.set_ylabel('Number of images')
        ax.set_ylim(0, max(counts) * 1.15)
        print(f'{title}: circles={counts[0]}, triangles={counts[1]}, '
              f'blue={counts[2]}, total={sum(counts)}')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_distribution.png'), dpi=150)
    plt.close()


def plot_sample_images():
    """Figure: a few original training images from each category."""
    set_seed(1)
    df = pd.read_csv(os.path.join(DATA_DIR, 'Train.csv'))
    df = df[~df['ClassId'].isin(EXCLUDED)]
    df['Cat'] = [LABEL_MAP[c] for c in df['ClassId']]
    fig, axes = plt.subplots(3, 6, figsize=(10, 5.5))
    for row, cat in enumerate(CATEGORIES):
        samples = df[df['Cat'] == row].sample(6, random_state=row + 1)
        for col, (_, r) in enumerate(samples.iterrows()):
            img = Image.open(os.path.join(DATA_DIR, r['Path'])).convert('RGB')
            axes[row, col].imshow(img)
            axes[row, col].axis('off')
        axes[row, 0].axis('on')
        axes[row, 0].set_xticks([])
        axes[row, 0].set_yticks([])
        for spine in axes[row, 0].spines.values():
            spine.set_visible(False)
        axes[row, 0].set_ylabel(cat, fontsize=12)
    plt.suptitle('Sample training images (originals) for each category')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_samples.png'), dpi=150)
    plt.close()


def plot_training_progress(history, title):
    """Figure: loss and accuracy curves of the best run."""
    epochs = range(1, len(history['loss']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(epochs, history['loss'], 'o-', color='#d62728')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training loss')
    axes[0].set_title('Training loss')
    axes[0].set_xticks(list(epochs))
    axes[1].plot(epochs, [a * 100 for a in history['train_acc']], 'o-',
                 label='Training accuracy')
    axes[1].plot(epochs, [a * 100 for a in history['test_acc']], 's-',
                 label='Test accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].set_xticks(list(epochs))
    axes[1].legend()
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_training_progress.png'), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, acc):
    """Figure: confusion matrix of the best run on the test set."""
    cm = confusion_matrix(y_true, y_pred)
    np.savetxt(os.path.join(OUT_DIR, 'confusion_matrix.csv'), cm,
               fmt='%d', delimiter=',')
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(3), CATEGORIES)
    ax.set_yticks(range(3), CATEGORIES)
    ax.set_xlabel('Predicted category')
    ax.set_ylabel('True category')
    ax.set_title(f'Confusion matrix (test accuracy = {acc * 100:.2f}%)')
    for i in range(3):
        for j in range(3):
            pct = cm[i, j] / cm[i].sum() * 100
            color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            ax.text(j, i, f'{cm[i, j]}\n({pct:.1f}%)', ha='center',
                    va='center', color=color)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_confusion_matrix.png'), dpi=150)
    plt.close()


def plot_predictions(y_true, y_pred):
    """Figure: original test images with the label predicted by the CNN."""
    set_seed(3)
    test_ds = SignDataset('Test.csv', base_tf)
    idx = random.sample(range(len(test_ds)), 10)
    wrong = [i for i in range(len(y_pred)) if y_pred[i] != y_true[i]]
    idx = idx[:10 - min(2, len(wrong))] + wrong[:2]   # include some mistakes
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for ax, i in zip(axes.flat, idx):
        img = Image.open(test_ds.paths[i]).convert('RGB')
        ax.imshow(img)
        ax.axis('off')
        ok = y_pred[i] == y_true[i]
        ax.set_title(f'Pred: {CATEGORIES[y_pred[i]]}\nTrue: {CATEGORIES[y_true[i]]}',
                     color='green' if ok else 'red', fontsize=10)
    plt.suptitle('Test images and the category predicted by the retrained CNN')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig_predictions.png'), dpi=150)
    plt.close()


# ------------------------------- main --------------------------------
if __name__ == '__main__':
    print('Device:', DEVICE)

    # 1) dataset preparation figures
    plot_distribution()
    plot_sample_images()

    # 2) transfer learning experiments
    results = []
    best = None
    for i, (lr, bs, ep, aug) in enumerate(EXPERIMENTS, start=1):
        print(f'Run {i}: lr={lr}, batch={bs}, epochs={ep}, augment={aug}', flush=True)
        t0 = time.time()
        model, hist, y_true, y_pred = train_model(lr, bs, ep, aug)
        minutes = (time.time() - t0) / 60
        acc = hist['test_acc'][-1]
        print(f'  -> final test accuracy = {acc * 100:.2f}% ({minutes:.1f} min)', flush=True)
        results.append({'Run': i, 'Learning Rate': lr, 'Batch Size': bs,
                        'Max Epochs': ep, 'Augmentation': 'Yes' if aug else 'No',
                        'Test Accuracy (%)': round(acc * 100, 2)})
        if best is None or acc > best['acc']:
            best = {'run': i, 'acc': acc, 'hist': hist,
                    'y_true': y_true, 'y_pred': y_pred,
                    'config': (lr, bs, ep, aug)}
        del model
        torch.cuda.empty_cache()

    # 3) results table
    table = pd.DataFrame(results)
    table.to_csv(os.path.join(OUT_DIR, 'results_table.csv'), index=False)
    print('\nResults table:')
    print(table.to_string(index=False))

    # 4) figures for the best run
    lr, bs, ep, aug = best['config']
    print(f"\nBest run: Run {best['run']} "
          f"(lr={lr}, batch={bs}, epochs={ep}, augment={aug}) "
          f"accuracy={best['acc'] * 100:.2f}%")
    plot_training_progress(best['hist'],
                           f"Best run (Run {best['run']}): lr={lr}, "
                           f"batch size={bs}, {ep} epochs, augmentation={'on' if aug else 'off'}")
    plot_confusion_matrix(best['y_true'], best['y_pred'], best['acc'])
    plot_predictions(best['y_true'], best['y_pred'])
    print('Done. Figures and results saved in', OUT_DIR)
