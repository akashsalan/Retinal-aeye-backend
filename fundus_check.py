import torch
import timm
from torchvision import transforms
from PIL import Image

# classes
CLASSES = ["fundus", "not_fundus"]

# transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# load model
model = timm.create_model(
    "efficientnet_b0",
    pretrained=False,
    num_classes=2
)

model.load_state_dict(
    torch.load("fundus_detector.pth", map_location="cpu")
)

model.eval()


def is_fundus(image):

    img = transform(image).unsqueeze(0)

    with torch.no_grad():

        outputs = model(img)

        probs = torch.softmax(outputs, dim=1)

        confidence, pred = torch.max(probs,1)

    label = CLASSES[pred.item()]
    conf = confidence.item()

    return label, conf