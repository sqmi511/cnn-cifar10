# CNN Image Classifier with Interpretability (CIFAR-10)

A convolutional neural network built from scratch in PyTorch to classify CIFAR-10 images into 10 categories, compared against a transfer learning baseline (ResNet18), with model interpretability via Grad-CAM and an interactive Streamlit demo.

## Motivation

Beyond just training a classifier, this project investigates *why* the model makes its decisions (via Grad-CAM) and *when* transfer learning actually helps versus training from scratch — both important, often-skipped questions in applied computer vision.

## Results Summary

| Model | Test Accuracy | Notes |
|---|---|---|
| From-scratch CNN (30 epochs, LR scheduling) | **84%** | 3 conv blocks, batchnorm, dropout, Adam + StepLR |
| Transfer learning (ResNet18, 10 epochs) | 70% | Partially frozen, no input resizing to 224×224 |

**Key finding:** the from-scratch CNN outperformed transfer learning in this setup. This is attributable to the resolution mismatch between CIFAR-10's 32×32 images and ImageNet's 224×224 pretraining resolution, combined with only partially unfreezing ResNet18's layers — a concrete demonstration that transfer learning's benefits are conditional on matching the pretrained model's expected input distribution, not automatic.

## Architecture (from-scratch CNN)

- 3 conv blocks: Conv2d → BatchNorm → ReLU → MaxPool (32→64→128 filters)
- Dropout (0.3) before both FC layers
- Adam optimizer, StepLR scheduler (halves LR every 10 epochs)
- Data augmentation: random crop + horizontal flip (train only)

## Training Curves

![Training curves](training_curves.png)

Test accuracy exceeds train accuracy for much of training — expected, since dropout and augmentation apply only during training, artificially suppressing train performance relative to clean test-time inference.

## Evaluation

### Confusion Matrix
![Confusion matrix](confusion_matrix.png)

Per-class accuracy ranges from 65% (cat) to 94% (car). The dominant error is the classic **cat/dog confusion** (136 cats misclassified as dogs, 99 dogs as cats) — the largest off-diagonal value in the matrix, consistent with published CIFAR-10 benchmarks and reflecting genuine visual similarity between the two classes at 32×32 resolution.

### Grad-CAM Interpretability
![Grad-CAM examples](gradcam_examples.png)

Grad-CAM visualizations confirm the model attends to semantically meaningful regions — a cat's ear, a ship's hull, a frog's head — rather than background artifacts, providing qualitative evidence the model learned genuine visual features rather than exploiting dataset biases.

## Interactive Demo

```bash
streamlit run app.py
```

Upload any image, get a live prediction with a class probability chart, and optionally toggle a Grad-CAM overlay showing what the model focused on. Note: since the model expects 32×32 inputs, real-world photos are downscaled significantly before classification, which can reduce accuracy compared to the clean CIFAR-10 test set — a domain shift consistent with what was observed in an earlier from-scratch MNIST project.

## Project Structure

cnn-cifar10/
├── src/
│ ├── dataset.py # CIFAR-10 loading, normalization, augmentation
│ ├── model.py # SimpleCNN architecture
│ ├── train.py # training loop with LR scheduling
│ ├── train_transfer.py # ResNet18 transfer learning baseline
│ ├── evaluate.py # confusion matrix, per-class accuracy
│ └── gradcam.py # Grad-CAM interpretability
├── app.py # Streamlit demo (upload + predict + Grad-CAM)
├── cnn_cifar10.pth # trained weights
├── training_curves.png
├── confusion_matrix.png
├── gradcam_examples.png
├── requirements.txt
└── README.md