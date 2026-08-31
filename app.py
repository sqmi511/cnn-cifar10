import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent / "src"))

import torch
import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt

from model import SimpleCNN
from gradcam import GradCAM, unnormalize
from dataset import CLASSES

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="CIFAR-10 CNN Classifier", layout="centered")


@st.cache_resource
def load_model():
    model = SimpleCNN().to(device)
    model.load_state_dict(torch.load("cnn_cifar10.pth", map_location=device))
    model.eval()
    return model


MEAN = np.array([0.4914, 0.4822, 0.4465])
STD = np.array([0.2470, 0.2435, 0.2616])


def preprocess_image(img: Image.Image):
    img = img.convert("RGB").resize((32, 32))
    arr = np.array(img).astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    tensor = torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    return tensor, img


st.title("CIFAR-10 Image Classifier")
st.caption("CNN trained from scratch in PyTorch (84% test accuracy) — classifies images into 10 categories: plane, car, bird, cat, deer, dog, frog, horse, ship, truck.")

model = load_model()

show_gradcam = st.toggle("Show Grad-CAM (what the model is looking at)", value=True)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    original_img = Image.open(uploaded_file)
    input_tensor, resized_img = preprocess_image(original_img)
    input_tensor = input_tensor.to(device)

    st.image(original_img, caption="Uploaded image", width=250)

    if st.button("Classify"):
        if show_gradcam:
            gradcam = GradCAM(model, target_layer=model.conv3)
            cam, pred_class = gradcam.generate(input_tensor)

            fig, axes = plt.subplots(1, 2, figsize=(6, 3))
            display_img = unnormalize(input_tensor.squeeze(0))

            axes[0].imshow(display_img)
            axes[0].set_title("Input (32x32)")
            axes[0].axis("off")

            axes[1].imshow(display_img)
            axes[1].imshow(cam, cmap="jet", alpha=0.5)
            axes[1].set_title("Grad-CAM")
            axes[1].axis("off")

            st.pyplot(fig)
        else:
            with torch.no_grad():
                output = model(input_tensor)
                pred_class = output.argmax(dim=1).item()

        st.subheader(f"Prediction: **{CLASSES[pred_class]}**")

        with torch.no_grad():
            probs = torch.softmax(model(input_tensor), dim=1).cpu().numpy()[0]
        st.bar_chart({CLASSES[i]: float(probs[i]) for i in range(10)})