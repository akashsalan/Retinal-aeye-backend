import base64
import io
import logging
import traceback
from datetime import datetime, timezone

import numpy as np
import torch
import timm
from torchvision import transforms
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from fundus_check import is_fundus
from report_generator import generate_report_pdf
from supabase_client import (
    upload_image,
    upload_pdf,
    insert_patient,
    insert_report,
    update_report_pdf,
    is_supabase_available,
)

# -----------------------------
# LOGGING
# -----------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("retinal-a-eye")

# -----------------------------
# CONSTANTS
# -----------------------------

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_MIME_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"}

# -----------------------------
# FASTAPI INIT
# -----------------------------

app = FastAPI(
    title="Retinal A-eye API",
    description="AI-Powered Retinal Disease Detection",
    version="2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# CLASSES
# -----------------------------

CLASSES = [
    "diabetic_retinopathy",
    "glaucoma",
    "normal",
    "retinitis_pigmentosa",
]

# -----------------------------
# DISEASE EXPLANATIONS
# -----------------------------

DISEASE_INFO = {
    "normal": {
        "description": "The retinal image appears healthy with normal vascular structure and optic disc appearance.",
        "features": [
            "Clear optic disc boundaries",
            "Healthy blood vessels",
            "No visible hemorrhages or lesions",
        ],
        "recommendation": "No retinal abnormalities detected. Routine eye checkups are recommended.",
    },
    "diabetic_retinopathy": {
        "description": "The model detected patterns associated with diabetic retinopathy, a complication of diabetes affecting retinal blood vessels.",
        "features": [
            "Microaneurysms",
            "Retinal hemorrhages",
            "Hard exudates",
        ],
        "recommendation": "A professional ophthalmologic evaluation is recommended, especially if the patient has diabetes.",
    },
    "glaucoma": {
        "description": "The model detected structural changes around the optic disc which are commonly associated with glaucoma.",
        "features": [
            "Increased cup-to-disc ratio",
            "Optic nerve head damage",
            "Possible nerve fiber thinning",
        ],
        "recommendation": "Intraocular pressure testing and glaucoma screening are recommended.",
    },
    "retinitis_pigmentosa": {
        "description": "The model detected pigmentation patterns consistent with retinitis pigmentosa, a genetic retinal disorder.",
        "features": [
            "Bone-spicule pigmentation",
            "Narrowed retinal blood vessels",
            "Optic disc pallor",
        ],
        "recommendation": "A retinal specialist consultation is recommended for further evaluation.",
    },
}

# -----------------------------
# IMAGE TRANSFORM
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# -----------------------------
# LOAD MODEL (Global singleton)
# -----------------------------

def load_model():
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=len(CLASSES),
    )
    model.load_state_dict(
        torch.load("best_retinal_model.pth", map_location="cpu")
    )
    model.eval()
    return model


model = load_model()
logger.info("Disease classification model loaded successfully.")

# -----------------------------
# HELPERS
# -----------------------------

def image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    """Convert a PIL Image to a base64-encoded data-URI string."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{encoded}"


def generate_gradcam_heatmap(image: Image.Image, input_tensor: torch.Tensor, pred_class: int) -> str | None:
    """
    Attempt to generate a Grad-CAM heatmap.
    Returns a base64 data-URI string on success, None on failure.
    """
    try:
        import cv2

        # Target the last convolutional block of EfficientNet-B0
        target_layer = model.conv_head  # timm's efficientnet exposes this

        activations = {}
        gradients = {}

        def forward_hook(module, inp, out):
            activations["value"] = out.detach()

        def backward_hook(module, grad_in, grad_out):
            gradients["value"] = grad_out[0].detach()

        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(backward_hook)

        # Forward pass (with grad enabled)
        output = model(input_tensor)
        model.zero_grad()
        target_score = output[0, pred_class]
        target_score.backward()

        fwd_handle.remove()
        bwd_handle.remove()

        # Compute Grad-CAM
        grads = gradients["value"]            # (1, C, H, W)
        acts = activations["value"]            # (1, C, H, W)
        weights = grads.mean(dim=(2, 3), keepdim=True)  # GAP over spatial dims
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalize to 0-255
        cam = cam - cam.min()
        if cam.max() != 0:
            cam = cam / cam.max()
        cam = np.uint8(255 * cam)

        # Resize to match original image
        orig_np = np.array(image.resize((224, 224)))
        cam_resized = cv2.resize(cam, (orig_np.shape[1], orig_np.shape[0]))
        heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(orig_np, 0.5, heatmap, 0.5, 0)

        overlay_pil = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        return image_to_base64(overlay_pil)

    except Exception as e:
        logger.warning(f"Grad-CAM generation failed: {e}")
        return None


# -----------------------------
# ROUTES
# -----------------------------

@app.get("/")
def root():
    return {"message": "Retinal A-eye AI API is running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "supabase_connected": is_supabase_available(),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(..., description="Retinal fundus image"),
    name: str = Form(..., description="Patient name"),
    age: str = Form(..., description="Patient age"),
    gender: str = Form(..., description="Patient gender"),
):
    # ---------------------------
    # INPUT VALIDATION
    # ---------------------------

    # Validate patient fields
    if not name.strip():
        raise HTTPException(status_code=422, detail="Patient name is required.")
    if not age.strip():
        raise HTTPException(status_code=422, detail="Patient age is required.")
    if not gender.strip():
        raise HTTPException(status_code=422, detail="Patient gender is required.")

    # Validate file type
    if file.content_type and file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Accepted: JPEG, PNG, BMP, TIFF, WebP.",
        )

    # Read file bytes
    try:
        contents = await file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to read uploaded file.")

    # Validate file size
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(contents) / (1024*1024):.1f} MB). Maximum allowed: {MAX_FILE_SIZE / (1024*1024):.0f} MB.",
        )

    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    # ---------------------------
    # IMAGE PROCESSING
    # ---------------------------

    try:
        pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode the uploaded file as a valid image.")

    # ---------------------------
    # FUNDUS CHECK
    # ---------------------------

    try:
        label, conf = is_fundus(pil_image)
    except Exception as e:
        logger.error(f"Fundus check failed: {e}")
        raise HTTPException(status_code=500, detail="Internal error during fundus validation.")

    if label == "not_fundus":
        return {
            "error": "Uploaded image does not appear to be a retinal fundus image. Please upload a valid retinal scan.",
            "fundus_confidence": round(conf * 100, 2),
        }

    # ---------------------------
    # DISEASE CLASSIFICATION
    # ---------------------------

    try:
        input_tensor = transform(pil_image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            confidence, pred = torch.max(probs, 1)

        pred_idx = pred.item()
        disease = CLASSES[pred_idx]
        confidence_pct = round(confidence.item() * 100, 2)
        all_probs = probs.squeeze().tolist()

    except Exception as e:
        logger.error(f"Model inference failed: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="AI model prediction failed. Please try again.")

    # ---------------------------
    # ENCODE ORIGINAL IMAGE
    # ---------------------------

    original_b64 = image_to_base64(pil_image)

    # ---------------------------
    # GRAD-CAM HEATMAP
    # ---------------------------

    heatmap_b64 = generate_gradcam_heatmap(pil_image, transform(pil_image).unsqueeze(0), pred_idx)

    # ---------------------------
    # SUPABASE INTEGRATION
    # ---------------------------

    image_url = None
    patient_id = None
    report_id = None

    try:
        # Upload image to storage
        image_url = upload_image(contents, file.filename)

        # Insert patient record
        age_int = int(age.strip()) if age.strip().isdigit() else 0
        patient_id = insert_patient(name.strip(), age_int, gender.strip())

        # Insert report record
        disease_label = disease.replace("_", " ").title()
        report_id = insert_report(patient_id, disease_label, confidence_pct, image_url or "")

    except Exception as e:
        logger.warning(f"Supabase integration error (non-fatal): {e}")
        # Continue — Supabase failures should not block the response

    # ---------------------------
    # BUILD RESPONSE
    # ---------------------------

    info = DISEASE_INFO[disease]
    disease_label = disease.replace("_", " ").title()

    return {
        # ── Flat fields (backward-compatible with frontend) ──
        "prediction": disease_label,
        "confidence": confidence_pct,
        "description": info["description"],
        "features": info["features"],
        "recommendation": info["recommendation"],
        "disclaimer": "This AI system is intended for educational and screening purposes only and should not replace professional medical diagnosis.",

        # ── Extended structured data ──
        "patient": {
            "name": name.strip(),
            "age": age.strip(),
            "gender": gender.strip(),
        },
        "probabilities": {
            cls.replace("_", " ").title(): round(p * 100, 2)
            for cls, p in zip(CLASSES, all_probs)
        },
        "raw_label": disease,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "image": {
            "original": original_b64,
            "heatmap": heatmap_b64,
        },

        # ── Supabase references ──
        "report_id": report_id,
        "image_url": image_url,
    }


@app.post("/generate-report")
async def generate_report(
    file: UploadFile = File(..., description="Retinal fundus image"),
    name: str = Form(..., description="Patient name"),
    age: str = Form(..., description="Patient age"),
    gender: str = Form("", description="Patient gender"),
    prediction: str = Form(..., description="Predicted disease"),
    confidence: float = Form(..., description="Confidence percentage"),
    description: str = Form("", description="Disease description"),
    features: str = Form("", description="Comma-separated features"),
    recommendation: str = Form("", description="Clinical recommendation"),
    heatmap_b64: str = Form("", description="Base64-encoded heatmap image"),
    original_b64: str = Form("", description="Base64-encoded original image"),
    report_id: str = Form("", description="Report ID for Supabase update"),
):
    """
    Generate a PDF medical screening report and return it as a downloadable file.
    Also uploads the PDF to Supabase storage and updates the report record.
    """

    # Validate required fields
    if not name.strip():
        raise HTTPException(status_code=422, detail="Patient name is required.")
    if not prediction.strip():
        raise HTTPException(status_code=422, detail="Prediction is required.")

    # Read uploaded image
    image_bytes = None
    try:
        image_bytes = await file.read()
    except Exception:
        logger.warning("Could not read image file for PDF report.")

    # Parse features list
    features_list = [f.strip() for f in features.split(",") if f.strip()] if features else []

    # Generate PDF
    try:
        pdf_bytes = generate_report_pdf(
            patient_name=name.strip(),
            patient_age=age.strip(),
            patient_gender=gender.strip(),
            prediction=prediction.strip(),
            confidence=confidence,
            description=description,
            features=features_list,
            recommendation=recommendation,
            image_bytes=image_bytes,
            heatmap_b64=heatmap_b64 or None,
            original_b64=original_b64 or None,
        )
    except Exception as e:
        logger.error(f"PDF generation failed: {e}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="PDF report generation failed.")

    # Upload PDF to Supabase storage
    pdf_date = datetime.now().strftime("%Y-%m-%d")
    safe_name = name.strip().replace(" ", "_")[:30]
    pdf_filename = f"{safe_name}_Retinal_Report_{pdf_date}.pdf"

    try:
        pdf_url = upload_pdf(pdf_bytes, pdf_filename)
        if report_id and pdf_url:
            update_report_pdf(report_id, pdf_url)
    except Exception as e:
        logger.warning(f"PDF upload/update failed (non-fatal): {e}")

    # Return PDF as downloadable response
    return StreamingResponse(
        io.BytesIO(pdf_bytes),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{pdf_filename}"',
        },
    )