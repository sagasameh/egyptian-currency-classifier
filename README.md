# Egyptian banknote classification

A convolutional network that recognises nine Egyptian banknote classes from a photo: 1, 5, 10, 10 (new), 20, 20 (new), 50, 100 and 200 EGP.

**Test result: 87.2% accuracy, 0.88 macro F1 on 290 held-out images.**

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| 1 EGP | 1.00 | 0.95 | 0.97 | 20 |
| 5 EGP | 0.74 | 0.97 | 0.84 | 35 |
| 10 EGP | 0.91 | 0.91 | 0.91 | 35 |
| 10 EGP (new) | 0.97 | 0.97 | 0.97 | 30 |
| 20 EGP | 0.91 | 0.57 | 0.70 | 35 |
| 20 EGP (new) | 0.85 | 0.97 | 0.91 | 30 |
| 50 EGP | 0.91 | 0.91 | 0.91 | 35 |
| 100 EGP | 0.79 | 0.86 | 0.82 | 35 |
| 200 EGP | 0.90 | 0.80 | 0.85 | 35 |
| **macro avg** | **0.89** | **0.88** | **0.88** | **290** |

## Why this is interesting

The hard pair is 20 EGP and 20 EGP (new). They share a colour family and a layout, and the model misses 43% of old 20s, mostly by calling them new 20s. 1 EGP is the opposite problem: perfect precision but only 60 training images behind it, so that score rests on 20 test images.

## Dataset

[Egyptian New Currency 2023](https://www.kaggle.com/datasets/belalsafy/egyptian-new-currency-2023) on Kaggle: 2,637 training images, 760 validation, 290 test, already split by the dataset author into `train/`, `valid/` and `test/` folders.

Class balance is uneven: 1 EGP has 60 training images while 20 EGP (new) has 346, so training uses balanced class weights.

## Model

Built from scratch, about 11.2M parameters:

- 224x224 RGB input, rescaled to 0..1
- augmentation: rotation, zoom, small shifts
- three convolutional blocks (32, 64, 128 filters, 3x3, ReLU, max pooling)
- flatten, dense 128, dropout 0.3
- softmax over 9 classes
- Adam, sparse categorical cross-entropy, early stopping on validation accuracy

## Running it

```bash
pip install -r requirements.txt

# expects a dataset folder with train/ valid/ test/ subfolders of class folders
python train.py --data-dir /path/to/dataset

python predict.py path/to/banknote.jpg
python app.py          # local Gradio demo
```

`train.py` writes `model.keras`, `metrics.json` and `confusion_matrix.png` into `outputs/`.

## Provenance and known limits

The results table comes from the original Colab training run on a T4 GPU, kept in `original_colab_run.ipynb`. The notebook's image outputs were removed to keep the file small; its printed results are intact. `train.py` is the same pipeline cleaned up for reuse; it drops the horizontal flip the original used, because a mirrored banknote is not a photo anyone takes.

Limits worth stating plainly: one split, no cross-validation, no transfer-learning baseline to show what a pretrained backbone would add, and the test images come from the same source as training, so a phone photo in poor light will do worse than 87%.

## Next steps

1. Fine-tune MobileNetV2 and compare it against this from-scratch model.
2. Collect more 1 EGP images, the weakest class by sample count.
3. Test on real phone photos in dim light, which is the actual use case.
