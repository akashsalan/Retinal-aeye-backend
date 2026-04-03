import torch
from torchvision import transforms
from PIL import Image

# -----------------------------
# IMAGE TRANSFORM
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------

def predict_image(model, image):

    """
    Predict retinal disease from input image

    Parameters:
    model : trained PyTorch model
    image : PIL Image

    Returns:
    predicted_class_index
    confidence_score
    probabilities
    """

    model.eval()

    img = transform(image).unsqueeze(0)

    with torch.no_grad():

        outputs = model(img)

        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs, 1)

    return pred.item(), confidence.item(), probs.squeeze().tolist()