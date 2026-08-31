import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from dataset import get_dataloaders, CLASSES
from model import SimpleCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CIFAR-10 normalization stats (must match dataset.py)
MEAN = np.array([0.4914, 0.4822, 0.4465])
STD = np.array([0.2470, 0.2435, 0.2616])


class GradCAM:
    """
    Grad-CAM: highlights which regions of an image most influenced the model's prediction,
    by looking at gradients flowing into the last convolutional layer.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, class_idx].backward()

        # Global average pool the gradients -> importance weight per channel
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)  # only positive influence

        # Resize to input image size
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to 0-1
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, class_idx


def unnormalize(img_tensor):
    """Converts a normalized tensor back to a displayable 0-1 RGB image."""
    img = img_tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * STD + MEAN
    return np.clip(img, 0, 1)


def visualize_gradcam(model, images, labels, num_samples=6, save_path="gradcam_examples.png"):
    gradcam = GradCAM(model, target_layer=model.conv3)  # last conv layer

    fig, axes = plt.subplots(2, num_samples, figsize=(3 * num_samples, 6))

    for i in range(num_samples):
        img_tensor = images[i:i+1].to(device)
        img_tensor.requires_grad = False

        cam, pred_class = gradcam.generate(img_tensor)
        original = unnormalize(images[i])

        true_label = CLASSES[labels[i].item()]
        pred_label = CLASSES[pred_class]

        axes[0, i].imshow(original)
        axes[0, i].set_title(f"True: {true_label}", fontsize=9)
        axes[0, i].axis("off")

        axes[1, i].imshow(original)
        axes[1, i].imshow(cam, cmap="jet", alpha=0.5)
        color = "green" if pred_label == true_label else "red"
        axes[1, i].set_title(f"Pred: {pred_label}", fontsize=9, color=color)
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    _, test_loader = get_dataloaders(batch_size=6)

    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("cnn_cifar10.pth", map_location=device))

    images, labels = next(iter(test_loader))
    visualize_gradcam(model, images, labels, num_samples=6)