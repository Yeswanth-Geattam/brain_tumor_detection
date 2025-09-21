# Brain Tumor Classification

This project implements a brain tumor classifier using **PyTorch** and **ResNet34**.

## Dataset
Use the Kaggle Brain Tumor MRI dataset:
- https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

Organize data as:
```
data/
  train/
    glioma/
    meningioma/
    pituitary/
    notumor/
  val/
  test/
```

## Usage
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Train the model:
   ```bash
   python train.py
   ```

3. Run inference:
   ```bash
   python predict.py
   ```

Model weights are saved as `brain_tumor_classifier.pth`.
