# 🐦 Bird Voice AI

**Audio classification system that identifies 10 bird species from sound recordings using transfer learning with YAMNet.**

[![Live Demo](https://img.shields.io/badge/🤗%20Hugging%20Face-Live%20Demo-yellow)](https://huggingface.co/spaces/aiadeel56/bird-voice-ai)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**Author:** Muhammad Adeel — [LinkedIn](https://www.linkedin.com/in/muhammadadeelai/) · [@adeeljames](https://github.com/adeeljames)

---

## 🎯 Overview

Bird Voice AI classifies bird species from short audio recordings using **transfer learning** on top of Google's pre-trained **YAMNet** audio embedding model. Upload or record a bird sound, and the app returns the predicted species, a confidence score, and a reference photo pulled live from Wikipedia.

**Supported species:** Crow, Hen, Pigeon, Sparrow, Eagle, Owl, Parrot, Duck, Cuckoo, Peacock

**[👉 Try the live demo on Hugging Face Spaces](https://huggingface.co/spaces/aiadeel56/bird-voice-ai)**

---

## 🧠 How It Works

1. **Audio input** — user uploads or records a bird sound (3+ seconds, MP3/WAV)
2. **Preprocessing** — audio is resampled to 16 kHz mono and padded/trimmed to 5 seconds
3. **Feature extraction** — Google's pre-trained **YAMNet** model converts audio into a 1024-dimensional embedding
4. **Classification** — a custom fully-connected neural network maps the embedding to one of 10 bird species
5. **Output** — predicted species, confidence scores for all classes, and a live Wikipedia photo of the detected bird

### Model Architecture

```
Input (1024-dim YAMNet embedding)
        │
Dense(256) → ReLU → BatchNorm → Dropout(0.4)
        │
Dense(128) → ReLU → BatchNorm → Dropout(0.3)
        │
Dense(64)  → ReLU → Dropout(0.2)
        │
Dense(10)  → Softmax  (10 bird species)
```

---

## 📊 Results

The model was evaluated on a held-out test set (15% of the data, 450 samples never seen during training):

| Metric | Score |
|---|---|
| **Test Accuracy** | **82.44%** |
| Test Loss | 1.1617 |
| Macro Avg F1-score | 0.82 |
| Weighted Avg F1-score | 0.82 |

### Per-class performance

| Species | Precision | Recall | F1-score |
|---|---|---|---|
| Crow | 0.85 | 0.91 | 0.88 |
| Hen | 0.74 | 0.78 | 0.76 |
| Pigeon | 0.86 | 0.84 | 0.85 |
| Sparrow | 0.80 | 0.91 | 0.85 |
| Eagle | 0.78 | 0.89 | 0.83 |
| Owl | 0.79 | 0.82 | 0.80 |
| Parrot | 0.83 | 0.67 | 0.74 |
| Duck | 0.93 | 0.82 | 0.87 |
| Cuckoo | 0.85 | 0.89 | 0.87 |
| Peacock | 0.82 | 0.71 | 0.76 |

### Dataset distribution

![Dataset Distribution](assets/dataset_distribution.png)

### Training curves

![Training Curves](assets/training_curves.png)

### Confusion matrix

![Confusion Matrix](assets/confusion_matrix.png)

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| Framework | TensorFlow 2.15 + Keras |
| Pre-trained model | YAMNet (Transfer Learning, TensorFlow Hub) |
| Audio processing | Librosa |
| Web UI | Gradio |
| Deployment | Hugging Face Spaces (ZeroGPU) |
| Training | Google Colab (T4 GPU) |

---

## 📁 Dataset

- **Source:** [Xeno-canto API v3](https://xeno-canto.org/) — the world's largest bird sound database
- **License:** Creative Commons
- **Size:** 1,000 recordings (100 per species), expanded to ~3,000 samples via data augmentation (pitch shift + time shift)
- **Preprocessing:** resampled to 16 kHz mono, trimmed/padded to 5-second clips

---

## 📂 Repository Structure

```
bird-voice-ai/
├── app.py                              # Gradio web app (Hugging Face Spaces entry point)
├── requirements.txt                    # Python dependencies
├── labels.json                         # Class labels + audio config metadata
├── saved_model/                        # Trained model (TensorFlow SavedModel format)
├── notebooks/
│   └── bird_voice_classifier.ipynb     # Full training notebook (data → training → export)
├── assets/                             # Result plots referenced in this README
│   ├── dataset_distribution.png
│   ├── training_curves.png
│   └── confusion_matrix.png
├── LICENSE
└── README.md
```

---

## 🚀 Running Locally

```bash
git clone https://github.com/adeeljames/bird-voice-ai.git
cd bird-voice-ai

pip install -r requirements.txt
python app.py
```

The app will start a local Gradio server (default: `http://localhost:7860`).

---

## 🔁 Reproducing Training

The complete training pipeline — data collection, preprocessing, augmentation, YAMNet feature extraction, model training, evaluation, and export — is documented step by step in [`notebooks/bird_voice_classifier.ipynb`](notebooks/bird_voice_classifier.ipynb). It was originally run on Google Colab with a T4 GPU.

---

## 🔗 Links

- **Live demo:** [Hugging Face Spaces](https://huggingface.co/spaces/aiadeel56/bird-voice-ai)
- **Author:** [Muhammad Adeel on LinkedIn](https://www.linkedin.com/in/muhammadadeelai/)

---

## 📝 License

Released under the [MIT License](LICENSE).

## 🙏 Acknowledgments

- [Google YAMNet](https://tfhub.dev/google/yamnet/1) — pre-trained audio embedding model
- [Xeno-canto](https://xeno-canto.org/) — bird sound database (Creative Commons)
- [Wikipedia](https://www.wikipedia.org/) — reference bird photos shown in the app
- [Hugging Face Spaces](https://huggingface.co/spaces) — model hosting
