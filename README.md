# 📱 AI Tremor-Print: Biometric Identification System

A cutting-edge biometric identification system using smartphone magnetometer sensors and fine-tuned AI models. This project demonstrates how to capture neuromuscular micro-tremors and magnetic orientation patterns to identify individuals with high precision.

**Perfect for:** Researchers, neuromuscular analysis, low-cost biometric systems, and accessibility applications.

---

## 🎯 Project Overview

This system uses:
- **Smartphone Magnetometer** - Captures hand tremors and grip patterns
- **DistilGPT2 LLM** - Learns individual biometric signatures
- **Low-VRAM Training** - Optimized for consumer GPUs (GTX 1050, Apple Silicon, etc.)
- **Real-time Verification** - Quick identity confirmation via sensor data

**Key Innovation:** Tremors and magnetic orientation are unique biomarkers—like fingerprints for your neuromuscular system!

---

## 🛠️ Phase 1: Data Collection

### 1. Install the Sensor App

Download the **Physics Toolbox Sensor Suite** to capture magnetometer data:
- **[Google Play Store](https://play.google.com/store/apps/details?id=com.chromedev.sensortoolbox)**
- **[Apple App Store](https://apps.apple.com/us/app/physics-toolbox-sensor-suite/id1079596287)**

### 2. Record the Baseline Files

Open the app and select **Magnetometer**. Ensure CSV export is enabled. Record **30 seconds** for each:

| File | Description | Instructions |
|------|-------------|--------------|
| `desk.csv` | Baseline/Control | Place phone flat on wooden desk. Don't move or touch. |
| `peter.csv` | Person A | Hold phone naturally in left hand while sitting/standing. |
| `jason.csv` | Person B | Second person holds phone same way in left hand. |

**Important:** Move CSV files to the project root folder (`~/biometric/`).

---

## 💻 Phase 2: System Setup

### Prerequisites
- Python 3.8+
- GPU recommended (CUDA 11.0+) - optimized for 2GB VRAM
- pip or conda

### Installation

**1. Clone the Repository**
```bash
git clone https://github.com/peterretief/biometric.git
cd biometric
```

**2. Create Virtual Environment**
```bash
# Using venv
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Or using conda
conda create -n biometric python=3.10
conda activate biometric
```

**3. Install Dependencies**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets pandas accelerate adafactor wikipedia
```

> **GPU Support:** The above installs CUDA 11.8. Adjust the URL for different CUDA versions or CPU-only.

---

## 🔄 Phase 3: The Code Pipeline

### Step 1️⃣: Feature Extraction (`conversion.py`)

Converts raw CSV sensor data into "biometric signatures" that the AI understands.

**What it does:**
- Reads magnetometer CSV files (Bx, By, Bz magnetic field components)
- Splits data into 2-second windows (100 samples @ ~50Hz)
- Calculates **Noise (Tremors)** = Standard Deviation of magnetic field
- Calculates **Tilt (Grip)** = Mean magnetic field values
- Creates JSON training data with instruction-response pairs

**Run it:**
```bash
python conversion.py
```

**Output:** `data.json` with biometric signatures

**Example data structure:**
```json
[
  {
    "instruction": "Noise[X=0.1234, Y=0.5678, Z=0.9012] Mean[X=45.23, Y=-12.34, Z=89.56]",
    "response": "The device is held by Peter."
  },
  {
    "instruction": "Noise[X=0.0567, Y=0.0234, Z=0.0890] Mean[X=50.12, Y=-5.67, Z=85.43]",
    "response": "The device is on a stationary desk."
  }
]
```

### Step 2️⃣: AI Training (`train.py`)

Fine-tunes DistilGPT2 to recognize your unique biometric patterns.

**What it does:**
- Loads `data.json` training data
- Tokenizes instruction-response pairs
- Trains for 50 epochs with gradient accumulation
- Saves checkpoints every 10 steps to `results/`
- Outputs final model to `my_trained_model/`

**Run it:**
```bash
python train.py
```

**Training takes:** ~10-30 minutes depending on GPU

**Configuration** (in `train.py`):

| Parameter | Default | Purpose |
|-----------|---------|---------|
| `num_train_epochs` | 50 | Train 50 times through data |
| `per_device_train_batch_size` | 1 | Batch size per GPU |
| `gradient_accumulation_steps` | 4 | Accumulate 4 steps = effective batch of 4 |
| `learning_rate` | 3e-5 | How much to update weights |
| `fp16` | True | Mixed precision (saves VRAM) |
| `save_strategy` | no | Don't save checkpoints (to save space) |

**Monitor training:**
```bash
ls -lh results/  # See checkpoint folders
tail results/runs/*/events.out*  # View loss curves (if tensorboard enabled)
```

### Step 3️⃣: Biometric Verification (`test_sensor.py`)

Run a "blind test"—verify the model can identify who held the phone.

**What it does:**
- Loads the trained model from `my_trained_model/`
- Extracts features from each CSV file (similar to Step 1)
- Prompts the model with biometric signature
- Checks if model correctly identifies the person

**Run it:**
```bash
python test_sensor.py
```

**Example output:**
```
File: desk.csv | Result: The device is on a stationary desk.
File: peter.csv | Result: The device is held by Peter.
File: jason.csv | Result: The device is held by Jason.
```

**Success Metric:** If the model correctly identifies all 3, it has learned the tremor patterns!

---

## 📁 Project Structure

```
.
├── README.md                # This guide
├── .gitignore              # Exclude large model files
├── train.py                # Main training script
├── conversion.py           # CSV → JSON feature extraction
├── test_sensor.py          # Verify model accuracy
├── gen_real_data.py        # (Optional) Generate test data
├── *.csv                   # Sensor data files (desk, peter, jason)
├── data.json              # Extracted biometric features
├── my_trained_model/      # Final trained model ✅
├── results/               # Training checkpoints (can be deleted)
└── venv/                  # Virtual environment (in .gitignore)
```

---

## 🚀 Quick Start (TL;DR)

```bash
# 1. Setup
git clone https://github.com/peterretief/biometric.git && cd biometric
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install transformers datasets pandas accelerate adafactor

# 2. Prepare data (ensure desk.csv, peter.csv, jason.csv are in folder)
python conversion.py

# 3. Train model
python train.py

# 4. Test
python test_sensor.py
```

---

## ⚙️ Advanced Configuration

### Adjust Training Parameters
Edit `TrainingArguments` in `train.py`:

```python
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=50,              # Increase for better accuracy
    per_device_train_batch_size=1,    # Reduce to 0 if OOM
    gradient_accumulation_steps=4,    # Increase for larger effective batch
    learning_rate=3e-5,               # Higher = faster learning, lower = more stable
    fp16=True,                        # Disable for CPU
    logging_steps=5,                  # Log every 5 steps
)
```

### Use Different Model
Replace `distilgpt2` with other models in `conversion.py`:
- `gpt2` - Larger, slower, more powerful
- `distilgpt2` - Lighter, faster (recommended)
- `microsoft/DialoGPT-small` - Conversational focus

---

## 🔍 How It Works: The Science

### Why Tremors Work as Biometrics

1. **Involuntary Movement** - Hand tremors are involuntary neurological signals
2. **Unique Signature** - Everyone has different tremor frequency and amplitude
3. **Reproducible** - The same person's tremors are consistent over time
4. **Hardware Independent** - Magnetometers are in every modern phone

### The Data Pipeline

```
Raw CSV Data
    ↓
[Bx, By, Bz values]
    ↓
Feature Extraction (30-sec windows)
    ↓
Noise (std) = tremor amplitude | Mean = orientation/grip
    ↓
Text Encoding: "Noise[X=0.12, Y=0.34, Z=0.56] Mean[X=45, Y=-10, Z=80]"
    ↓
LLM Training
    ↓
"The device is held by Peter."
```

### Loss & Metrics Interpretation

| Metric | Meaning | Target |
|--------|---------|--------|
| **Loss** | Model's prediction error | < 0.5 |
| **Grad Norm** | How much weights change | Stabilizes over time |
| **Accuracy** | Correct identifications | > 90% |

---

## 🐛 Troubleshooting

### Out of Memory (OOM)
```bash
# In train.py, reduce batch size:
per_device_train_batch_size=0    # Use only gradient accumulation
gradient_accumulation_steps=2    # Reduce from 4

# Or use smaller model:
model_name = "distilgpt2"  # Already the smallest
```

### No GPU Available
```bash
# Verify CUDA:
python -c "import torch; print(torch.cuda.is_available())"

# If False, CPU will be used (slow):
device = "cpu"  # Falls back automatically
```

### Model Not Found
```bash
# Ensure files exist in project root:
ls -la desk.csv peter.csv jason.csv
python conversion.py  # Regenerate data.json
python train.py      # Train model
```

### Poor Accuracy
- **Collect more data** - Record multiple 30-sec sessions
- **Increase epochs** - Change `num_train_epochs` to 100
- **Balance data** - Ensure equal samples from each person
- **Check CSV format** - Columns must be: Bx, By, Bz, Timestamp, etc.

---

## 📚 Medical/Clinical Notes

This system demonstrates:
- **Actigraph Equivalent** - Smartphone magnetometer ≈ clinical actigraph
- **Motor Control Assessment** - Tremor magnitude indicates neurological stability
- **Remote Monitoring** - No wearables needed, just a phone
- **Accessibility** - Low-cost alternative to expensive biometric hardware

**For researchers:** Standard deviation of magnetic field is equivalent to Power Spectral Density (PSD) of tremor frequencies.

---

## 📝 License

MIT License - Use freely for research and commercial projects.

**Author:** Peter Retief  
**Date:** 2024-2026  
**Repository:** https://github.com/peterretief/biometric

---

## 🤝 Contributing

Have improvements? Issues? Pull requests welcome!

**To contribute:**
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 💡 Tips & Best Practices

- ✅ **Do:** Collect data in consistent environment (same room, same position)
- ✅ **Do:** Test multiple times per person for reliability
- ✅ **Do:** Keep model size small for real-time inference
- ❌ **Don't:** Use phone on moving surface (car, train)
- ❌ **Don't:** Record while vibrating or shaking
- ❌ **Don't:** Mix multiple phones (each has different sensor calibration)

---

## 🎓 Further Reading

- [LLM Fine-tuning Best Practices](https://huggingface.co/docs/transformers/training)
- [Tremor Classification in Neurology](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6927389/)
- [Smartphone Sensors for Health Monitoring](https://ieeexplore.ieee.org/document/8695649/)

**Questions?** Open an issue on GitHub!
