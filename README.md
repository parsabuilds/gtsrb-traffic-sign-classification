# GTSRB Traffic Sign Classification with Transfer Learning

Fine-tunes an ImageNet-pretrained ResNet50 (PyTorch) to classify German traffic
signs from the GTSRB benchmark into three shape categories (circles, triangles,
and blue signs), reaching **99.83% test accuracy** on 11,310 test images.

**Author:** Parsa Rajabi
**Course:** Machine Vision

---

## Overview

Traffic-sign recognition is a core perception task for driver assistance and
self-driving systems. This project takes the 43-class German Traffic Sign
Recognition Benchmark (GTSRB), remaps it into three shape-based categories, and
retrains a pretrained CNN with transfer learning instead of training from
scratch.

Six training runs compare learning rates, mini-batch sizes, epoch counts, and
data augmentation. The best model is analyzed with a confusion matrix,
per-class accuracy, and example predictions.

---

## Dataset

The [GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
(~39k training / ~12k test images) is downloaded automatically through
`kagglehub` on first run. Six of the 43 labels are excluded (6, 12, 14, 32, 41,
42) and the remaining 37 classes are remapped:

| Category  | Original labels  | Train images | Test images |
|-----------|------------------|--------------|-------------|
| Circle    | 0-5, 7-10, 15-17 | 18,420       | 6,030       |
| Triangle  | 11, 13, 18-31    | 11,130       | 3,510       |
| Blue sign | 33-40            | 5,639        | 1,770       |

![Sample training images](results/fig_samples.png)

![Category distribution](results/fig_distribution.png)

---

## Method

- **Model:** torchvision ResNet50 pretrained on ImageNet, final fully connected
  layer replaced with a new 3-output layer, whole network fine-tuned
- **Input pipeline:** images resized to 224x224, ImageNet normalization
- **Training:** SGD with momentum 0.9, cross-entropy loss, mixed precision (AMP)
  on GPU
- **Augmentation (optional per run):** random horizontal reflection and random
  x/y translations up to 10% of the image size

---

## Results

| Run | Learning Rate | Batch Size | Epochs | Augmentation | Test Accuracy |
|-----|---------------|------------|--------|--------------|---------------|
| 1   | 0.001         | 64         | 3      | No           | **99.83%**    |
| 2   | 0.0001        | 64         | 3      | No           | 99.20%        |
| 3   | 0.0001        | 64         | 3      | Yes          | 99.15%        |
| 4   | 0.0001        | 32         | 3      | Yes          | 99.62%        |
| 5   | 0.00001       | 64         | 3      | Yes          | 77.56%        |
| 6   | 0.0001        | 64         | 5      | Yes          | 99.43%        |

The learning rate mattered most: anything at 0.001 or 0.0001 clears 99%, while
0.00001 is too slow to converge in a few epochs. The best run misclassified
only 19 of 11,310 test images, and errors concentrate on dark, blurry, or
washed-out signs.

![Training progress](results/fig_training_progress.png)

![Confusion matrix](results/fig_confusion_matrix.png)

![Example predictions](results/fig_predictions.png)

The full write-up is in [`report/Report_ParsaRajabi.pdf`](report/Report_ParsaRajabi.pdf).

---

## Project Structure

| Path        | Purpose                                                        |
|-------------|----------------------------------------------------------------|
| `train.py`  | Everything: dataset download/remapping, the six transfer-learning runs, evaluation, and figure generation |
| `results/`  | Generated figures and CSV tables (distribution, accuracy table, confusion matrix) |
| `report/`   | Project report (PDF)                                           |

---

## Requirements

- Python 3.10+
- PyTorch + torchvision (CUDA build recommended)

```bash
pip install -r requirements.txt
```

---

## Usage

```bash
python3 train.py
```

The script downloads the dataset (cached after the first run), trains all six
configurations, prints per-epoch progress, and regenerates every figure and CSV
in `results/`. On an RTX 4080 each run takes about 2-4 minutes; on CPU expect
much longer.
