# 📖 HOWTO: Complete Setup & Training Guide

A detailed, step-by-step guide to get the biometric tremor system running from scratch.

---

## Table of Contents
1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Data Collection](#data-collection)
4. [Feature Extraction](#feature-extraction)
5. [Model Training](#model-training)
6. [Testing & Verification](#testing--verification)
7. [Troubleshooting](#troubleshooting)
8. [Advanced Configuration](#advanced-configuration)

---

## Prerequisites

### Hardware Requirements
- **Computer:** Any laptop/desktop (Mac, Linux, Windows)
- **GPU:** Optional but recommended (NVIDIA/AMD/Apple Silicon)
- **Storage:** 500MB free disk space
- **RAM:** 4GB minimum (8GB+ recommended)

### Software Requirements
- **Python 3.8+** — [Download here](https://www.python.org/downloads/)
- **Git** — [Download here](https://git-scm.com/)
- **Android/iOS phone** — For sensor data collection

### Google Account (Optional)
For downloading Physics Toolbox Sensor Suite app

---

## Installation

### Step 1: Clone the Repository

```bash
# Clone from GitHub
git clone https://github.com/peterretief/biometric.git
cd biometric

# Or download as ZIP and extract
# Then navigate to the folder
```

**Verify:** You should see files like `README.md`, `train.py`, `conversion.py`

```bash
ls -la
# Output should include:
# -rw-r--r--  README.md
# -rw-r--r--  train.py
# -rw-r--r--  conversion.py
# ...
```

### Step 2: Create Virtual Environment

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Verify activation:** Your terminal should show `(venv)` at the start

```bash
which python  # macOS/Linux
# /path/to/biometric/venv/bin/python

where python  # Windows
# C:\path\to\biometric\venv\Scripts\python.exe
```

### Step 3: Install Dependencies

```bash
# Upgrade pip first
pip install --upgrade pip

# Install PyTorch (choose your system)

# Option A: GPU (CUDA 11.8) — NVIDIA GPUs
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Option B: GPU (CUDA 12.1) — Newer NVIDIA GPUs
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Option C: CPU Only (slower, but works anywhere)
pip install torch torchvision torchaudio

# Option D: Apple Silicon (M1/M2/M3 Macs)
pip install torch torchvision torchaudio

# Then install the rest
pip install transformers datasets pandas accelerate adafactor wikipedia

# Install all at once:
pip install torch torchvision torchaudio transformers datasets pandas accelerate adafactor wikipedia
```

**Verify installation:**
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
```

---

## Data Collection

### Setup: Install Sensor App

1. **Android Users:**
   - Open Google Play Store
   - Search for "**Physics Toolbox Sensor Suite**"
   - Install by Vieyra Software

2. **iPhone Users:**
   - Open Apple App Store
   - Search for "**Physics Toolbox Sensor Suite**"
   - Install by Vieyra Software

### Record Baseline Files

The system needs 3 baseline recordings:

#### 1. Stationary Desk (`desk.csv`) — Control Reference

1. Open **Physics Toolbox Sensor Suite**
2. Select **Magnetometer** from the sensor list
3. Place phone **flat on a wooden or non-metallic desk**
4. Tap **Start** and record for **exactly 30 seconds**
5. Keep the desk completely still (don't vibrate or touch)
6. Tap **Stop** and export as **CSV**
7. Save as: **`desk.csv`**
8. Move to project folder

**Why this matters:** Baseline shows what a stationary environment looks like (magnetic noise ≈ 0)

#### 2. Person A (`peter.csv`) — Your Hand Baseline

1. Open **Physics Toolbox Sensor Suite**
2. Select **Magnetometer**
3. **Hold the phone naturally in your left hand** (about chest height)
4. Tap **Start** and record for **exactly 30 seconds**
5. Keep your hand as still as possible (but don't freeze—be natural!)
6. Tap **Stop** and export as **CSV**
7. Save as: **`peter.csv`** (or replace "peter" with your name)
8. Move to project folder

**Why 30 seconds?** Enough data to capture tremor patterns without being too noisy

#### 3. Person B (`jason.csv`) — Second Person

1. Ask a friend/colleague to hold the phone in their **left hand**
2. Same process as above: 30 seconds, natural position
3. Export as **CSV**
4. Save as: **`jason.csv`** (or their name)
5. Move to project folder

### File Verification

Check the CSV files in your project folder:

```bash
ls -lh *.csv
# Output:
# -rw-r--r--  desk.csv
# -rw-r--r--  peter.csv
# -rw-r--r--  jason.csv
```

**CSV Format Check:**
```bash
head -5 desk.csv
# Output should show columns: Bx, By, Bz, Timestamp (or similar)
```

---

## Feature Extraction

Now convert raw sensor data into biometric signatures.

### Understanding `conversion.py`

This script:
1. Reads CSV files
2. Splits data into 2-second windows (100 samples)
3. Calculates **Noise** = Standard Deviation (tremor amplitude)
4. Calculates **Mean** = Grip orientation/tilt
5. Creates `data.json` with instruction-response pairs

### Run Feature Extraction

```bash
# Ensure you're in the project folder with CSV files
python conversion.py
```

**Expected output:**
```
Processing desk.csv...
Processing peter.csv...
Processing jason.csv...
Created data.json with 45 samples!
```

**Verify output:**
```bash
# Check data.json was created
ls -la data.json

# View sample content
head -20 data.json
# Shows instruction-response pairs like:
# "instruction": "Noise[X=0.1234, Y=0.5678, Z=0.9012] Mean[X=45.23, Y=-12.34, Z=89.56]"
# "response": "The device is held by Peter."
```

### Troubleshooting Data Missing

```bash
# If "data.json not found" error:

# 1. Check CSV files exist
ls *.csv

# 2. Check CSV format (should have Bx, By, Bz columns)
head -1 desk.csv

# 3. If columns different, edit conversion.py to match your CSV columns
# Look for: chunk['Bx'], chunk['By'], chunk['Bz']
# And adjust to your actual column names
```

---

## Model Training

Now train the AI model to recognize tremor patterns.

### Understanding `train.py`

This script:
1. Loads `data.json`
2. Tokenizes each instruction-response pair
3. Fine-tunes DistilGPT2 for 50 epochs
4. Saves model to `my_trained_model/`

### Run Training

```bash
# Make sure data.json exists first
python train.py
```

**Initial output:**
```
Using device: cuda
Loading dataset...
Starting training...
```

**Training progress:**
```
Epoch 1/50, Step 5: Loss = 2.345
Epoch 1/50, Step 10: Loss = 1.987
...
Epoch 50/50, Step 100: Loss = 0.234
Training complete!
Saving model...
```

**Typical timing:**
- GPU (NVIDIA GTX 1050+): 10-30 minutes
- GPU (Apple Silicon): 15-40 minutes
- CPU: 1-3 hours

### Monitor Training in Real-time

**In a separate terminal:**
```bash
# Watch GPU usage (Linux/Mac)
watch nvidia-smi

# Or check training directory
ls -lh results/
# Shows checkpoint folders (if enabled)
```

### Understanding Loss

```
Loss = prediction error on training data
Target: Loss < 0.5 (lower = better)

0-0.5:   Excellent fit
0.5-1.0: Good fit
1.0-2.0: Model still learning
2.0+:    May need more data or tuning
```

### After Training

```bash
# Check model was saved
ls -la my_trained_model/
# Should contain: config.json, model.safetensors, tokenizer.json

# View file sizes
du -sh my_trained_model/
# Usually ~200-300MB
```

---

## Testing & Verification

Now verify the model correctly identifies tremor patterns.

### Run Test Script

```bash
python test_sensor.py
```

**Expected output:**
```
Testing model on sensor data...

File: desk.csv
Result: The device is on a stationary desk.

File: peter.csv
Result: The device is held by Peter.

File: jason.csv
Result: The device is held by Jason.

✓ All tests passed!
```

### Interpreting Results

**Success Criteria:**
- ✅ Model identifies each person correctly
- ✅ Model identifies desk as stationary
- ✅ No obvious misidentifications

**If some fail:**
- Model may need more training data
- Try increasing epochs in `train.py` (50 → 100)
- Collect more sensor samples (multiple 30-sec sessions)
- Ensure CSV data quality is good

### Test on New Data

```bash
# Record a new 30-second sample
# Export as: new_sample.csv

# Then test manually in Python:
python -c "
import torch
import pandas as pd
from transformers import GPT2Tokenizer, GPT2LMHeadModel

model = GPT2LMHeadModel.from_pretrained('./my_trained_model')
tokenizer = GPT2Tokenizer.from_pretrained('./my_trained_model')

df = pd.read_csv('new_sample.csv')
nx, ny, nz = df['Bx'].std(), df['By'].std(), df['Bz'].std()
mx, my, mz = df['Bx'].mean(), df['By'].mean(), df['Bz'].mean()

prompt = f'Instruction: Noise[X={round(nx,4)}, Y={round(ny,4)}, Z={round(nz,4)}] Mean[X={round(mx,2)}, Y={round(my,2)}, Z={round(mz,2)}]\nResponse:'
inputs = tokenizer(prompt, return_tensors='pt')
output = model.generate(inputs.input_ids, max_new_tokens=15)
print(tokenizer.decode(output[0]))
"
```

---

## Troubleshooting

### Common Issues & Solutions

#### 1. `ModuleNotFoundError: No module named 'torch'`

```bash
# Solution: Install dependencies
pip install torch transformers datasets pandas accelerate adafactor wikipedia

# Verify
python -c "import torch; print(torch.__version__)"
```

#### 2. `torch.cuda.OutOfMemoryError: GPU out of memory`

```bash
# In train.py, reduce batch size:
per_device_train_batch_size = 0  # Use only gradient accumulation
gradient_accumulation_steps = 2  # Reduce from 4

# Then retrain:
python train.py
```

#### 3. `FileNotFoundError: desk.csv not found`

```bash
# Check files exist
ls *.csv

# If missing, download example files or record new ones
# Then run conversion.py again
python conversion.py
```

#### 4. `data.json not found` error in train.py

```bash
# Run conversion.py first
python conversion.py

# Verify it created data.json
ls data.json

# Then run training
python train.py
```

#### 5. `Model accuracy is poor (<50%)`

**Solutions in order:**
1. Collect more data (record 3+ sessions per person)
2. Increase training epochs: `num_train_epochs = 100`
3. Check CSV format has correct columns (Bx, By, Bz)
4. Ensure data is balanced (same number per person)
5. Try different model: `model_name = "gpt2"` (slower but more powerful)

#### 6. `No GPU available` / CPU is slow

```bash
# Check GPU detection
python -c "import torch; print(torch.cuda.is_available())"

# If False, either:
# A) GPU not supported (falls back to CPU)
# B) CUDA not installed properly

# Try reinstalling PyTorch for your GPU
# See Installation section for correct PyTorch version
```

#### 7. CSV columns don't match (Bx not found)

```bash
# Check your CSV column names
head -1 desk.csv

# If columns are different (e.g., "X", "Y", "Z" instead of "Bx", "By", "Bz"):
# Edit conversion.py and replace:
# OLD: nx, ny, nz = chunk['Bx'].std(), chunk['By'].std(), chunk['Bz'].std()
# NEW: nx, ny, nz = chunk['X'].std(), chunk['Y'].std(), chunk['Z'].std()

python conversion.py  # Re-run
python train.py       # Retrain
```

#### 8. Training is very slow / doesn't progress

```bash
# Check if CPU is being used (and you have a GPU)
python -c "import torch; print(f'GPU available: {torch.cuda.is_available()}')"

# If False on NVIDIA system, reinstall CUDA PyTorch:
pip uninstall torch
pip install torch --index-url https://download.pytorch.org/whl/cu118

# Also check system CUDA version:
nvidia-smi  # Shows CUDA version

# Match PyTorch CUDA to your system CUDA
```

---

## Advanced Configuration

### Customize Training Parameters

Edit `training_args` in `train.py`:

```python
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=50,                    # ← Increase for better accuracy
    per_device_train_batch_size=1,          # ← Reduce if OOM
    gradient_accumulation_steps=4,          # ← More steps = larger effective batch
    learning_rate=3e-5,                     # ← Higher = faster learning
    fp16=True,                              # ← Keep True for mixed precision (saves VRAM)
    logging_steps=5,                        # ← Log progress every N steps
    save_strategy="steps",                  # ← Save checkpoints (optional)
    save_steps=100,                         # ← Save every 100 steps
)
```

### Use Different AI Model

In `train.py`, replace model name:

```python
model_name = "distilgpt2"      # ← Current: fast, ~80M params
model_name = "gpt2"            # ← Larger, slower, ~124M params (better accuracy)
model_name = "gpt2-medium"     # ← Even larger, ~355M params
```

**Trade-offs:**
- Smaller = faster training, less VRAM, lower accuracy
- Larger = slower training, more VRAM, higher accuracy

### Add More People

1. Record new CSV files: `alice.csv`, `bob.csv`, etc.
2. Edit `conversion.py`:

```python
# Find this section:
files = [('desk.csv', 'on a stationary desk'), 
         ('peter.csv', 'held by Peter'), 
         ('jason.csv', 'held by Jason')]

# Add more:
files = [('desk.csv', 'on a stationary desk'), 
         ('peter.csv', 'held by Peter'), 
         ('jason.csv', 'held by Jason'),
         ('alice.csv', 'held by Alice'),      # ← Add new
         ('bob.csv', 'held by Bob')]          # ← Add new
```

3. Re-run pipeline:
```bash
python conversion.py
python train.py
python test_sensor.py
```

### Save & Load Checkpoints

```bash
# Training checkpoints (if save_strategy="steps")
ls -la results/
# Shows: checkpoint-100/, checkpoint-200/, etc.

# Load a specific checkpoint
from transformers import GPT2LMHeadModel
model = GPT2LMHeadModel.from_pretrained("./results/checkpoint-200")
```

### Export Model for Deployment

```bash
# Model is saved in: my_trained_model/
# Contains:
# - model.safetensors (weights)
# - config.json (configuration)
# - tokenizer.json (vocabulary)

# Copy entire folder for deployment:
cp -r my_trained_model/ /path/to/deployment/
```

---

## Next Steps

1. ✅ Complete installation & setup
2. ✅ Collect sensor data (3 CSV files)
3. ✅ Run feature extraction (`conversion.py`)
4. ✅ Train model (`train.py`)
5. ✅ Verify results (`test_sensor.py`)

**Now you can:**
- Improve accuracy by collecting more data
- Add more people to the system
- Deploy model to production
- Use for research/publications

---

## Need Help?

- **GitHub Issues:** https://github.com/peterretief/biometric/issues
- **Troubleshooting:** See section above
- **Feature Request:** Describe your use case
- **Bug Report:** Include error message + steps

---

**Happy training! 🚀**

**Author:** Peter Retief | **Last Updated:** April 2026

