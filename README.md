# 🧠 CNN Autoencoder on MNIST Digits

A **Convolutional Autoencoder** built with TensorFlow/Keras that compresses handwritten MNIST digit images into a compact 128-dimensional latent space and reconstructs them back — all without any labels (self-supervised learning).

---

## 📐 Architecture

```
INPUT IMAGE          (batch, 28, 28,  1)
  ↓ Conv2D(32, 3×3) + MaxPooling
                     (batch, 14, 14, 32)
  ↓ Conv2D(64, 3×3) + MaxPooling
                     (batch,  7,  7, 64)
  ↓ Flatten
                     (batch, 3136)
  ↓ Dense(128)  ← BOTTLENECK
                     (batch,  128)   ~6× compressed
─────────────────────────────────────────────────
  ↓ Dense(3136) + Reshape
                     (batch,  7,  7, 64)
  ↓ Conv2DTranspose(64) + UpSampling
                     (batch, 14, 14, 64)
  ↓ Conv2DTranspose(32) + UpSampling
                     (batch, 28, 28, 32)
  ↓ Conv2DTranspose(1, sigmoid)
OUTPUT IMAGE         (batch, 28, 28,  1)  ✓
```

> **Compression Ratio:** 784 pixels → 128 neurons (**~6× reduction**)

---

## 📊 Results

### Original | Reconstructed | Difference Heatmap

![Autoencoder Reconstruction Results](Result/Result.png)

---

## 🗂️ Project Structure

```
CNN-Autoencoder/
├── Autoencoder_MNIST.ipynb   # Main notebook
├── Result/
│   └── Result.png            # Reconstruction output
└── README.md
```

---

## 🚀 How to Run

### On Google Colab (Recommended)
1. Upload `Autoencoder_MNIST.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Click **Runtime → Run All**
3. MNIST loads automatically — no extra installs needed!

### Locally
```bash
pip install tensorflow numpy matplotlib scikit-learn
jupyter notebook Autoencoder_MNIST.ipynb
```

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `tensorflow` | Model building & training |
| `numpy` | Array operations |
| `matplotlib` | Visualizations |
| `scikit-learn` | t-SNE latent space visualization |

> MNIST dataset is **built into Keras** — no extra download needed.

---

## 📋 Notebook Sections

| # | Section |
|---|---|
| 1 | Import libraries |
| 2 | Load MNIST digits (60k train / 10k test) |
| 3 | Normalize + reshape to `(N, 28, 28, 1)` |
| 4 | Visualize sample digits |
| 5 | Build Encoder model |
| 6 | Build Decoder model |
| 7 | Assemble full Autoencoder |
| 8 | Shape walkthrough — every layer printed |
| 9 | Train for 15 epochs |
| 10 | Loss & MSE training curves |
| 11 | Reconstruction visualization |
| 12 | t-SNE latent space visualization |
| 13 | Save models as `.h5` |

---

## 👤 Author

**Muhammad Anas**  
📧 miananns567@gmail.com  
🐙 [github.com/MuhammadAnas4774](https://github.com/MuhammadAnas4774)
