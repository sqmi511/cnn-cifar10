import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')


def get_dataloaders(batch_size: int = 64, data_dir: str = "./data"):
    """
    Loads CIFAR-10, applies normalization + light augmentation for training.
    Returns train and test DataLoaders.
    """
    # Training transforms: augmentation helps generalization
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    # Test transforms: no augmentation, just normalize
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    print("Downloading/loading CIFAR-10...")
    train_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    test_set = torchvision.datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Train: {len(train_set)} images, Test: {len(test_set)} images")
    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()

    # Sanity check: inspect one batch
    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")  # [batch_size, 3, 32, 32]
    print(f"Labels: {[CLASSES[l] for l in labels[:8]]}")