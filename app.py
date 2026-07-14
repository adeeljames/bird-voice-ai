"""
Bird Voice AI - Enhanced Gradio Web App for HuggingFace Spaces
================================================================
Audio classification model that identifies 10 bird species from sound recordings
using Transfer Learning with YAMNet (Google's pre-trained audio model).

Shows bird photo + scientific name + description with each prediction.

Author: Muhammad Adeel
LinkedIn: https://www.linkedin.com/in/muhammadadeelai/
Handle: @muhammadadeelai

Deployment: HuggingFace Spaces (Gradio SDK)
Training: Google Colab T4 GPU (free)
Data: Xeno-canto API v3 (free, world's largest bird sound database)
"""

import os
import json
import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
import gradio as gr
import requests
import spaces

@spaces.GPU
def _warmup():
    """Dummy GPU function so HF Spaces ZeroGPU detects GPU usage at startup."""
    pass

# ============================================================
# CONFIGURATION
# ============================================================
MODEL_DIR = "./saved_model"
LABELS_FILE = "./labels.json"
YAMNET_URL = "https://tfhub.dev/google/yamnet/1"

# ============================================================
# BIRD INFORMATION (for rich UI display with Wikipedia photos)
# ============================================================
BIRD_INFO = {
    "crow": {
        "scientific": "Corvus corone (Carrion Crow)",
        "description": "Highly intelligent black bird found across Europe and Asia. Known for problem-solving and tool use.",
        "image_url": "Carrion_crow"
    },
    "hen": {
        "scientific": "Gallus gallus (Red Junglefowl / Chicken)",
        "description": "Domesticated fowl, one of the most common birds in the world. Males (roosters) are known for their crowing.",
        "image_url": "Chicken"
    },
    "pigeon": {
        "scientific": "Columba livia (Rock Dove / Common Pigeon)",
        "description": "Found in cities worldwide. Ancestor of all domestic pigeon breeds. Excellent navigators.",
        "image_url": "Rock_dove"
    },
    "sparrow": {
        "scientific": "Passer domesticus (House Sparrow)",
        "description": "Small social bird found near human habitation worldwide. One of the most widely distributed wild birds.",
        "image_url": "House_sparrow"
    },
    "eagle": {
        "scientific": "Aquila chrysaetos (Golden Eagle)",
        "description": "Majestic bird of prey, one of the largest eagles. Known for incredible hunting skills and vision.",
        "image_url": "Golden_eagle"
    },
    "owl": {
        "scientific": "Strix aluco (Tawny Owl)",
        "description": "Nocturnal bird of prey with excellent hearing and vision. Famous for its 'twit-twoo' call.",
        "image_url": "Tawny_owl"
    },
    "parrot": {
        "scientific": "Psittacula krameri (Rose-ringed Parakeet)",
        "description": "Colorful parrot known for its ability to mimic human speech. Found in Africa and South Asia.",
        "image_url": "Rose-ringed_parakeet"
    },
    "duck": {
        "scientific": "Anas platyrhynchos (Mallard)",
        "description": "Most common duck species. Males have distinctive green head. Found in wetlands worldwide.",
        "image_url": "Mallard"
    },
    "cuckoo": {
        "scientific": "Cuculus canorus (Common Cuckoo)",
        "description": "Famous for its distinctive call and brood parasitism (lays eggs in other birds' nests).",
        "image_url": "Common_cuckoo"
    },
    "peacock": {
        "scientific": "Pavo cristatus (Indian Peacock)",
        "description": "Known for the male's spectacular iridescent tail feathers. National bird of India.",
        "image_url": "Indian_peafowl"
    },
}

# ============================================================
# LOAD MODEL & LABELS
# ============================================================
print("=" * 60)
print("Bird Voice AI - Loading models...")
print("Author: Muhammad Adeel (@muhammadadeelai)")
print("=" * 60)

# Load labels (created during training in Colab)
with open(LABELS_FILE, "r") as f:
    labels_info = json.load(f)

BIRD_NAMES = labels_info["birds"]
SAMPLE_RATE = labels_info["sample_rate"]
DURATION = labels_info["duration"]
TARGET_SAMPLES = int(SAMPLE_RATE * DURATION)

print(f"Labels loaded: {len(BIRD_NAMES)} birds")
print(f"Birds: {', '.join(BIRD_NAMES)}")
print(f"Sample rate: {SAMPLE_RATE} Hz")
print(f"Duration: {DURATION} seconds")

# Load YAMNet (for feature extraction on new audio)
print("\nLoading YAMNet from TensorFlow Hub...")
print("(First run may take 1-2 minutes to download ~50MB)")
yamnet_model = hub.load(YAMNET_URL)
print("YAMNet loaded successfully!")

# Load trained classifier (your custom model from Colab)
print("\nLoading trained classifier...")
classifier = tf.saved_model.load(MODEL_DIR)
print("Classifier loaded successfully!")

print("\n" + "=" * 60)
print(f"READY! Bird Voice AI can classify {len(BIRD_NAMES)} bird species.")
print("=" * 60)


# ============================================================
# PREDICTION FUNCTION
# ============================================================
def classify_bird(audio_file):
    """
    Classify a bird from an audio file.
    Returns: (label_dict, markdown_summary, image_path)
    """
    if audio_file is None:
        empty_result = {bird: 0.0 for bird in BIRD_NAMES}
        return empty_result, "## Please upload or record a bird sound first.", None

    try:
        # Load audio with librosa (auto-converts to mono and resamples)
        audio, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)

        # Pad with zeros if shorter than target, trim if longer
        if len(audio) < TARGET_SAMPLES:
            audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)), mode="constant")
        else:
            audio = audio[:TARGET_SAMPLES]

        # Extract YAMNet embeddings (1024-dim features)
        _, embeddings, _ = yamnet_model(audio)
        # Average across time frames -> single 1024-dim vector
        avg_embedding = tf.reduce_mean(embeddings, axis=0).numpy()

        # Predict using our trained classifier
        input_tensor = tf.convert_to_tensor(avg_embedding[np.newaxis, :], dtype=tf.float32)
        predictions = classifier(input_tensor)[0].numpy()

        # Format output for Gradio Label component
        result = {bird: float(predictions[i]) for i, bird in enumerate(BIRD_NAMES)}

        # Get top prediction
        top_bird = BIRD_NAMES[np.argmax(predictions)]
        confidence = float(np.max(predictions)) * 100

        # Build rich markdown summary with bird info
        info = BIRD_INFO.get(top_bird, {})
        scientific = info.get("scientific", "")
        description = info.get("description", "")
        image_url = info.get("image_url", "")

        summary = f"""## Bird Detected: **{top_bird.upper()}**

### Confidence: {confidence:.1f}%

**Scientific Name:** {scientific}

**About this bird:** {description}
"""

        # Download bird image to a temporary file
        # Wikipedia requires a proper User-Agent header, otherwise it blocks requests
        image_path = None
        wiki_title = image_url  # holds the Wikipedia article title, e.g. "Mallard"
        headers = {
            "User-Agent": "BirdVoiceAI/1.0 (Portfolio project by Muhammad Adeel; https://www.linkedin.com/in/muhammadadeelai/)"
        }
        try:
            summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{wiki_title}"
            summary_resp = requests.get(summary_url, timeout=15, headers=headers)
            if summary_resp.status_code == 200:
                summary_data = summary_resp.json()
                thumb_url = (
                    summary_data.get("thumbnail", {}).get("source")
                    or summary_data.get("originalimage", {}).get("source")
                )
                if thumb_url:
                    img_resp = requests.get(thumb_url, timeout=15, headers=headers)
                    if img_resp.status_code == 200 and len(img_resp.content) > 1000:
                        image_path = f"/tmp/bird_{top_bird}.jpg"
                        with open(image_path, "wb") as f:
                            f.write(img_resp.content)
        except Exception as e:
            print(f"Image fetch error: {e}")

        return result, summary, image_path

    except Exception as e:
        empty_result = {bird: 0.0 for bird in BIRD_NAMES}
        return empty_result, f"## Error processing audio\n\n`{str(e)}`", None


# ============================================================
# BUILD GRADIO INTERFACE
# ============================================================
with gr.Blocks(
    title="Bird Voice AI - by Muhammad Adeel",
    theme=gr.themes.Soft(primary_hue="green", secondary_hue="blue"),
    css="""
    .gradio-container {max-width: 1000px !important; margin: auto !important;}
    h1 {text-align: center; color: #2d5016 !important;}
    h3 {text-align: center; color: #4a7c2e !important;}
    """,
) as demo:

    # Header
    gr.Markdown("""
    # Bird Voice AI
    ### Audio Classification for 10 Bird Species - Powered by Transfer Learning

    **Built by [Muhammad Adeel](https://www.linkedin.com/in/muhammadadeelai/)** | Portfolio Project | @muhammadadeelai

    ---

    Upload a bird sound recording (MP3/WAV, 3+ seconds) or use your microphone.
    The AI will identify which of 10 bird species it is - and show you a photo of the bird!

    **Supported birds:** Crow, Hen, Pigeon, Sparrow, Eagle, Owl, Parrot, Duck, Cuckoo, Peacock
    """)

    # Main interface
    with gr.Row():
        # Left column: Input
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                label="Upload or Record Bird Sound",
                type="filepath",
                sources=["upload", "microphone"],
            )
            classify_btn = gr.Button(
                "Classify Bird",
                variant="primary",
                size="lg",
            )

        # Right column: Output
        with gr.Column(scale=1):
            bird_image = gr.Image(
                label="Detected Bird",
                type="filepath",
                height=280,
            )
            summary_output = gr.Markdown("### Results will appear here after you click 'Classify Bird'")
            label_output = gr.Label(
                label="All Bird Probabilities",
                num_top_classes=10,
            )

    # Wire up the button
    classify_btn.click(
        fn=classify_bird,
        inputs=audio_input,
        outputs=[label_output, summary_output, bird_image],
    )

    # Examples section
    gr.Markdown("""
    ---

    ### How It Works

    1. Audio is converted to 16 kHz mono
    2. **YAMNet** (Google's pre-trained audio model) extracts 1024 audio features
    3. A custom neural network classifies the features into 10 bird species
    4. Output shows the predicted bird + photo + confidence for all species

    ### Tech Stack

    | Component | Tool |
    |-----------|------|
    | Framework | TensorFlow 2.15 + Keras |
    | Pre-trained Model | YAMNet (Transfer Learning) |
    | Audio Processing | Librosa |
    | Web UI | Gradio |
    | Training GPU | Google Colab T4 (free) |
    | Hosting | HuggingFace Spaces (free) |

    ### About This Project

    This is a portfolio project by **Muhammad Adeel** demonstrating:
    - Transfer Learning with pre-trained audio models
    - End-to-end ML pipeline (data collection -> training -> deployment)
    - Audio/signal processing with data augmentation (pitch shift + time shift)
    - Cloud deployment on free infrastructure

    The model was trained on free bird sound recordings from [Xeno-canto](https://xeno-canto.org/)
    (Creative Commons license) using Google Colab's free T4 GPU.

    ### Author

    **Muhammad Adeel** - [@muhammadadeelai](https://www.linkedin.com/in/muhammadadeelai/)

    *This project demonstrates transfer learning for audio classification - trained on free data,
    built using open datasets, open pre-trained models, and cloud-based training and hosting.*
    """)


# ============================================================
# LAUNCH APP
# ============================================================
if __name__ == "__main__":
    demo.launch()
