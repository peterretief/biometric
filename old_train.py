import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import load_dataset
import os

# 1. Force PyTorch to be more efficient with fragmented memory
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 2. Setup Device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 3. Load Model and Tokenizer
model_name = "distilgpt2" 
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token 

model = GPT2LMHeadModel.from_pretrained(model_name).to(device)

# 4. Load Data
if not os.path.exists("data.json"):
    print("Error: data.json not found!")
    exit()

dataset = load_dataset("json", data_files="data.json", split="train")

# 5. Preprocess - Using max_length=64 to save massive amounts of VRAM
def tokenize_function(examples):
    texts = [f"Instruction: {i}\nResponse: {r}{tokenizer.eos_token}" for i, r in zip(examples["instruction"], examples["response"])]
    tokenized = tokenizer(texts, padding="max_length", truncation=True, max_length=64)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 6. Training Arguments - The "2GB VRAM Survival Kit"
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=5,
    per_device_train_batch_size=1,   
    gradient_accumulation_steps=8,   # High accumulation to compensate for tiny batch
    fp16=True,                        # 16-bit precision cuts memory use in half
    optim="adafactor",               # Much lighter on VRAM than the default AdamW
    logging_steps=10,
    save_strategy="no",              
    report_to="none"
)

# 7. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# 8. Run
print("Starting ultra-low memory training...")
try:
    trainer.train()
    model.save_pretrained("./my_trained_model")
    tokenizer.save_pretrained("./my_trained_model")
    print("\nSuccess! Model saved to './my_trained_model'")
except torch.OutOfMemoryError:
    print("\nOOM Error: Still not enough memory. Try closing Firefox/Chrome and running again.")

