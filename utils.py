import torch
import timm

# -----------------------------
# CLASS LABELS
# -----------------------------

CLASSES = [
    "diabetic_retinopathy",
    "glaucoma",
    "normal",
    "retinitis_pigmentosa"
]


# -----------------------------
# DISEASE INFORMATION
# -----------------------------

DISEASE_INFO = {

"normal": {
"description":
"The retinal image appears healthy with normal retinal structures including blood vessels and optic disc.",

"features":[
"No visible hemorrhages",
"Healthy retinal blood vessels",
"Normal optic disc structure"
],

"recommendation":
"No retinal disease detected. Routine eye examinations are recommended."
},

"diabetic_retinopathy": {
"description":
"The model detected signs consistent with Diabetic Retinopathy, a complication of diabetes that damages retinal blood vessels.",

"features":[
"Microaneurysms in retinal vessels",
"Retinal hemorrhages",
"Hard exudates or lipid deposits"
],

"recommendation":
"A comprehensive retinal examination is recommended, especially for patients with diabetes."
},

"glaucoma": {
"description":
"The model detected structural changes in the optic disc area commonly associated with glaucoma.",

"features":[
"Increased cup-to-disc ratio",
"Optic nerve damage indicators",
"Possible thinning of retinal nerve fiber layer"
],

"recommendation":
"Intraocular pressure testing and glaucoma screening are recommended."
},

"retinitis_pigmentosa": {
"description":
"The image shows patterns consistent with Retinitis Pigmentosa, a genetic retinal degenerative disease.",

"features":[
"Bone-spicule pigmentation",
"Narrowed retinal blood vessels",
"Optic disc pallor"
],

"recommendation":
"A retinal specialist consultation is recommended for further evaluation."
}

}

# -----------------------------
# MODEL LOADING FUNCTION
# -----------------------------

def load_model(model_path):

    model = timm.create_model(
        "efficientnet_b0",
        pretrained=False,
        num_classes=len(CLASSES)
    )

    model.load_state_dict(
        torch.load(model_path, map_location="cpu")
    )

    model.eval()

    return model