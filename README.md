# 🧠 End-to-End Visual Text Reasoning Without Transcription

## 📌 Project Overview
This project explores a novel approach to understanding text in images **without performing explicit OCR (Optical Character Recognition)**.

Instead of converting images → text → meaning, this model learns to:
> **directly infer the semantic meaning of text from raw pixels**

### 💡 Example
| Input Image | Output |
|------------|--------|
| "STOP"     | warning |
| "50% OFF"  | advertisement |
| "TURN LEFT"| instruction |

---

## 🚀 Motivation
Traditional pipelines:
***Image → OCR → Text → NLP → Meaning***


This project proposes:
***Image → CNN/Transformer → Meaning***


👉 Skipping transcription entirely.

This mimics how humans often understand signs **without consciously reading every letter**.

---

## 🧠 Model Architecture

### 🔹 Components:
- **Pretrained CNN (MobileNetV2)**  
  Extracts visual features from text images

- **Lightweight reasoning head**  
  Small dense layers (transformer-inspired)

- **Classifier**  
  Predicts semantic category

### ⚙️ Design Goals:
- Lightweight (runs on CPU / low RAM)
- Minimal training time
- No large datasets required

---

## 📂 Project Structure
visual_text_reasoning_transformer/
│
├─ data/
│ ├─ train/
│ ├─ val/
│
├─ models/
│
├─ src/
│ ├─ dataset.py
│ ├─ model.py
│ ├─ train.py
│ ├─ eval.py
│ └─ utils.py
│
├─ generate_dataset.py
├─ requirements.txt
└─ README.md


---

## 🧪 Dataset

Synthetic dataset generated using `generate_dataset.py`.

### Classes:
- warning
- advertisement
- info
- instruction
- other

### Features:
- Random fonts
- Random colors
- Slight rotations
- Position variations

---

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 🏗️ Generate Dataset

```bash
python generate_dataset.py
```

This creates:

data/train/
data/val/

---

## 🏋️ Training

```bash
python src/train.py
```

Model will be saved in:

```bash
models/visual_text_reasoning_model.h5
```
---

## 📊 Key Idea

This project introduces:

🧬 Visual Text Reasoning Without Transcription

A paradigm where:

The model does not read text explicitly
Instead, it learns meaning directly from visual patterns

---

## ⚠️ Limitations

Works on simple synthetic data
Limited vocabulary
Not comparable to full OCR systems

---

## 🔮 Future Work

Add attention-based transformer layers
Train on real-world datasets
Handle noisy / occluded text
Extend to sentence-level reasoning

---

## 👨‍💻 Author

Student project for Deep Learning course
Focus: CNN + Transformer-inspired models

---

## ⭐ Why This Project Is Interesting

Breaks traditional OCR pipeline
Combines vision + reasoning
Lightweight and efficient
Conceptually novel for academic projects
