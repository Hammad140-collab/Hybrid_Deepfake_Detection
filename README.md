# Modular Hybrid Spatial-Spectral Deepfake Detector

This project modularizes a working hybrid deepfake detector into separate packages for data, models, training, evaluation, and utilities.

## Folder layout

```text
train_set/
  subclass_1/
    0_real/*.jpg
    1_fake/*.jpg
  subclass_2/
    0_real/*.jpg
    1_fake/*.jpg

val_set/
  subclass_1/
    0_real/*.jpg
    1_fake/*.jpg
  subclass_2/
    0_real/*.jpg
    1_fake/*.jpg

test_set/
  subclass_1/
    0_real/*.jpg
    1_fake/*.jpg
  subclass_2/
    0_real/*.jpg
    1_fake/*.jpg
```

Flat layout also works:

```text
train_set/
  0_real/*.jpg
  1_fake/*.jpg
```

## Install

```bash
pip install -r requirements.txt
```

## Train

```bash
python train.py \
  --train_root /path/to/train_set \
  --val_root /path/to/val_set \
  --out_dir ./runs/exp1 \
  --epochs 20 \
  --batch_size 32 \
  --image_size 224 \
  --pretrained_backbone \
  --use_source_head \
  --amp
```

## Validate best checkpoint

```bash
python validate.py \
  --val_root /path/to/val_set \
  --checkpoint ./runs/exp1/best_auc.pt \
  --out_dir ./validation_results \
  --amp
```

## Test on separate test dataset

```bash
python test.py \
  --test_root /path/to/test_set \
  --checkpoint ./runs/exp1/best_auc.pt \
  --out_dir ./test_results \
  --amp
```

## Notes

- `train.py` uses train and validation datasets separately. No internal split is performed.
- `validate.py` evaluates only on the validation dataset.
- `test.py` evaluates only on the test dataset.
- The source head is optional. Enable it only if top-level subclass folders are meaningful source categories.
- FFT preprocessing is performed inside the dataset class.


## Class / subclass selection

You can restrict each run to specific top-level subclass/source folders.

Training example:
```bash
python train.py --train_root /data/train --val_root /data/val --train_classes progan stylegan2 --val_classes progan stylegan2
```

Validation example:
```bash
python validate.py --val_root /data/val --checkpoint ./runs/exp1/best_auc.pt --classes progan stylegan2
```

Test example:
```bash
python test.py --test_root /data/test --checkpoint ./runs/exp1/best_auc.pt --classes progan stylegan2
```
# Hybrid_Deepfake_Detection
# Hybrid_Deepfake_Detection
# Hybrid_Deepfake_Detection
