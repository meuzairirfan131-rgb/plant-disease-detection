import os

# Force TensorFlow to use CPU on Render
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import os
import sys
import json
import argparse

# --- Settings that must be set BEFORE TensorFlow and Gradio are imported ---
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"        # no online telemetry
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                # hide TensorFlow info messages

# --- Confidence thresholds ---
# GATE    = how sure the first model must be that the image is a leaf / flower / other
# DISEASE = how sure the disease model must be before it names a disease
# Change the numbers here, or run:  python app.py --gate 0.80 --disease 0.90
parser = argparse.ArgumentParser()
parser.add_argument("--gate", type=float, default=0.80)
parser.add_argument("--disease", type=float, default=0.90)
args = parser.parse_args()
GATE_THRESHOLD = args.gate
DISEASE_THRESHOLD = args.disease

import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import gradio as gr
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# --- Check that all 4 model files exist ---
NEEDED = ["plant_final.keras", "gate_model.keras", "class_names.json", "gate_classes.json"]
missing = [n for n in NEEDED if not os.path.isfile(n)]
if missing:
    print("\nERROR: these files are missing:")
    for n in missing:
        print("   -", n)
    print("Put them in the same folder as app.py, with exactly these names, and run again.")
    sys.exit(1)

# --- Load the two trained models and their class names ---
disease_model = tf.keras.models.load_model("plant_final.keras")
gate_model    = tf.keras.models.load_model("gate_model.keras")
with open("class_names.json") as f:
    class_names = json.load(f)               # the 38 disease class names
with open("gate_classes.json") as f:
    gate_classes = json.load(f)              # ['leaf', 'flower_or_other_plant', 'not_a_leaf']

GATE_NAMES = {"leaf": "Plant leaf",
              "flower_or_other_plant": "Flower / other plant",
              "not_a_leaf": "Not a leaf"}

print(f"\nGate threshold: {GATE_THRESHOLD} | Disease threshold: {DISEASE_THRESHOLD}\n")


def pretty(name):
    # 'Tomato___Late_blight' -> 'Tomato - Late blight'
    return name.replace("___", " - ").replace("_", " ")


def predict(img):
    # BACKEND: runs every time a visitor uploads an image
    if img is None:
        return {}, "Please upload an image."

    # Same preprocessing as training, shared by both models
    img = img[..., :3]                                   # drop the transparency channel if there is one
    x = tf.image.resize(img, (224, 224))                 # same resize as training
    x = preprocess_input(tf.cast(x, tf.float32))         # same normalization as training
    x = tf.expand_dims(x, 0)                             # add the batch dimension: (1, 224, 224, 3)

    # Stage 1: what kind of image is it?
    g = gate_model.predict(x, verbose=0)[0]              # 3 probabilities
    gi = int(np.argmax(g))                               # the most likely gate class
    gate_result = {GATE_NAMES[c]: float(p) for c, p in zip(gate_classes, g)}

    if g[gi] < GATE_THRESHOLD:
        return gate_result, "Not sure what this is. Please upload a clear photo of a single leaf."
    if gate_classes[gi] == "not_a_leaf":
        return gate_result, "This does not look like a plant leaf. Please upload a photo of a leaf."
    if gate_classes[gi] == "flower_or_other_plant":
        return gate_result, ("This looks like a flower or a plant outside the 14 supported crops, "
                             "so it cannot be checked for disease here.")

    # Stage 2: it is a leaf, so find the disease
    d = disease_model.predict(x, verbose=0)[0]           # 38 probabilities
    top3 = np.argsort(d)[::-1][:3]                       # the 3 most likely classes
    result = {pretty(class_names[i]): float(d[i]) for i in top3}

    if d[top3[0]] < DISEASE_THRESHOLD:
        return result, "Leaf detected, but the disease prediction is not confident. Try a clearer, closer photo."
    return result, f"Prediction: {pretty(class_names[top3[0]])} ({d[top3[0]] * 100:.1f}% confidence)"


# FRONT END: an upload box on the left, the results on the right
demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="numpy", label="Upload an image"),
    outputs=[gr.Label(num_top_classes=3, label="Prediction details"),
             gr.Textbox(label="Result")],
    title="Plant Disease Detection",
    description="Upload a photo of a plant leaf. The system first checks that it is a leaf, then predicts the disease (38 classes).",
)

if __name__ == "__main__":
    import os

demo.launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", "10000"))
)