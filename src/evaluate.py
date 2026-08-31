import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from dataset import get_dataloaders, CLASSES
from model import SimpleCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_model(path="cnn_cifar10.pth"):
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


def get_all_predictions(model, loader):
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


def per_class_accuracy(preds, labels):
    print(f"\n{'Class':<10} {'Accuracy':>10}")
    print("-" * 22)
    for i, class_name in enumerate(CLASSES):
        mask = labels == i
        acc = (preds[mask] == labels[mask]).mean()
        print(f"{class_name:<10} {acc:>10.2%}")


def plot_confusion_matrix(preds, labels, save_path="confusion_matrix.png"):
    cm = confusion_matrix(labels, preds)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix - CIFAR-10 CNN")

    # Annotate cells with counts
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)

    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    _, test_loader = get_dataloaders()
    model = load_trained_model()

    preds, labels = get_all_predictions(model, test_loader)

    overall_acc = (preds == labels).mean()
    print(f"Overall test accuracy: {overall_acc:.2%}")

    per_class_accuracy(preds, labels)
    plot_confusion_matrix(preds, labels)