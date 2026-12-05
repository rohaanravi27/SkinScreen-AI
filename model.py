import torch
import timm

from pathlib import Path
from PIL import Image
from torchvision import transforms


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "swinv2_experiment3_best.pth"

MODEL_NAME = "swinv2_cr_small_224"

DEVICE = torch.device("cpu")

IMAGE_SIZE = 224


# ==========================================
# LOAD SWINV2 MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    # Load class names
    class_names = list(checkpoint["class_names"])

    if len(class_names) != 46:
        raise ValueError(
            f"Expected 46 classes, but found {len(class_names)}"
        )

    # Create SwinV2 architecture
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,
        num_classes=len(class_names)
    )

    # Load trained weights
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    print("SwinV2 Experiment 3 loaded successfully!")
    print("Number of classes:", len(class_names))

    return model, class_names


# ==========================================
# IMAGE PREPROCESSING
# ==========================================

transform = transforms.Compose([

    transforms.Resize(256),

    transforms.CenterCrop(IMAGE_SIZE),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    )

])


# ==========================================
# TOP 5 IMAGE PREDICTIONS
# ==========================================

def predict_image(model, class_names, image, top_k=5):

    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    # Convert image to RGB
    image = image.convert("RGB")

    # Apply preprocessing
    image_tensor = transform(image).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    # Model inference
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

    # Get Top K predictions
    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=min(top_k, len(class_names)),
        dim=1
    )

    # Prepare prediction results
    results = []

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):

        predicted_class = class_names[index.item()]

        confidence_score = probability.item() * 100

        results.append({

            "class_name": predicted_class,

            "confidence": confidence_score

        })

    return results