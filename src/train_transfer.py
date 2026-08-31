import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import matplotlib.pyplot as plt
import time

from dataset import get_dataloaders
from train import evaluate  # reuse the same evaluate function

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def build_transfer_model(num_classes: int = 10):
    """
    Loads a ResNet18 pretrained on ImageNet, replaces the final layer for CIFAR-10's 10 classes.
    Freezes early layers (already know general features), fine-tunes later layers.
    """
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    # Freeze all layers first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze the last block + replace final FC layer (these get fine-tuned)
    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new FC layer, trainable by default

    return model.to(device)


def train_transfer(epochs: int = 10, batch_size: int = 64, lr: float = 0.001):
    train_loader, test_loader = get_dataloaders(batch_size=batch_size)

    model = build_transfer_model()
    criterion = nn.CrossEntropyLoss()
    # Only optimize the unfrozen parameters
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    start_time = time.time()

    for epoch in range(epochs):
        model.train()
        correct, total, loss_sum = 0, 0, 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        train_loss = loss_sum / total
        train_acc = correct / total
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch+1}/{epochs} | train_loss={train_loss:.4f} test_loss={test_loss:.4f} "
              f"train_acc={train_acc:.4f} test_acc={test_acc:.4f}")

    elapsed = time.time() - start_time
    print(f"\nTransfer learning training time: {elapsed/60:.1f} minutes")

    torch.save(model.state_dict(), "resnet18_transfer_cifar10.pth")
    print("Model saved to resnet18_transfer_cifar10.pth")

    return model, history, elapsed


if __name__ == "__main__":
    model, history, elapsed = train_transfer(epochs=10, batch_size=64, lr=0.001)

    plt.figure(figsize=(6, 4))
    plt.plot(history["train_acc"], label="train")
    plt.plot(history["test_acc"], label="test")
    plt.title("Transfer Learning (ResNet18) Accuracy")
    plt.xlabel("Epoch")
    plt.legend()
    plt.savefig("transfer_learning_curves.png")
    plt.show()