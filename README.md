# 🤟 Indian Sign Language (ISL) Recognition

A state-of-the-art gesture recognition system for Indian Sign Language, leveraging **Spatial-Temporal Graph Convolutional Networks (ST-GCN)** and **Bidirectional LSTMs**. This project translates 36 ISL signs (A-Z, 0-9) into text in real-time.

---

## 🚀 Key Features

- **Spatial-Temporal Architecture**: Combines **Dual-Hand GCNs** (Spatial) with **Bidirectional LSTMs** (Temporal) for fluid gesture recognition.
- **Robust Feature Engineering**: Extracts 316-dimensional vectors containing 3D coordinates, bone direction vectors, bone lengths, and inter-joint angles.
- **Advanced Augmentation**: Includes 3D Affine transformations, Targeted Joint Noise, and MixUp temporal proxies.
- **Generative Adversarial Synthesis (GAN)**: Built-in GAN to synthesize rare gestures and balance the dataset.
- **Intelligent Fallback**: K-NN latent memory bank fallback ensures high accuracy even when GCN confidence is low.
- **Premium UI**: Glassmorphic Gradio interface with real-time webcam streaming and REST API support.

---

## 🛠️ Installation

This project uses `uv` for ultra-fast dependency management.

```powershell
# Clone the repository
git clone <repo-url>
cd ISL

# Initialize environment and install dependencies
uv venv
.\.venv\Scripts\activate
uv sync
```

---

## 📂 Dataset Structure

The system expects an explicitly split dataset for maximum evaluation integrity:

```text
data/
├── Train/        # 36 folders (0-9, A-Z)
├── Validation/   # 36 folders (0-9, A-Z)
└── Test/         # 36 folders (0-9, A-Z)
```

---

## 🏎️ Usage Pipeline

### 1. Preprocess Data
Convert raw images into 3D landmark features:
```powershell
uv run python src/collect_data.py --data_dir ./data --output ./data/landmark_data
```

### 2. Synthesize Data (Optional)
Use the GAN to generate synthetic training samples:
```powershell
uv run python src/model_best.py --mode gan
```

### 3. Train Model
Train the ST-GCN + LSTM architecture:
```powershell
uv run python src/model_best.py --mode train
```

### 4. Launch Application
Start the interactive UI with real-time webcam support:
```powershell
uv run python src/model_best.py --mode ui
```

---

## 🏗️ Architecture Detail

### Spatial Modeling (GCN)
We model the hand as a graph $G(V, E)$ where joints are vertices and bones are edges. The **DualHandGCN** processes both hands simultaneously, preserving spatial topology that standard feed-forward networks ignore.

### Temporal Modeling (LSTM)
Gestures are processed as sequences of 8 frames. A **Bidirectional LSTM** layer captures the motion dynamics, eliminating the flickering typical of frame-by-frame classifiers.

---

## 📜 License
MIT License. Built for accessibility and educational purposes.