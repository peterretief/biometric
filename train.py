import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel, Trainer, TrainingArguments
from datasets import load_dataset
import os

# 1. Memory Optimization
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. Load Model and Tokenizer
model_name = "distilgpt2" 
tokenizer = GPT2Tokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token 
model = GPT2LMHeadModel.from_pretrained(model_name).to(device)

# 3. Load and SHUFFLE Data
# Shuffling is critical so the model doesn't see 50 'Peter' rows then 50 'Jason' rows
if not os.path.exists("data.json"):
    print("Error: data.json not found!")
    exit()

dataset = load_dataset("json", data_files="data.json", split="train")
dataset = dataset.shuffle(seed=42) # Mixes Peter and Jason together

def tokenize_function(examples):
    texts = [f"Instruction: {i}\nResponse: {r}{tokenizer.eos_token}" for i, r in zip(examples["instruction"], examples["response"])]
    tokenized = tokenizer(texts, padding="max_length", truncation=True, max_length=64)
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 4. Training Arguments - Boosted for Identity Detection
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=50,             # Increased epochs: the model needs to 'study' longer
    per_device_train_batch_size=1,   
    gradient_accumulation_steps=4,   
    learning_rate=3e-5,              # Slightly higher learning rate to force change
    fp16=True,                       
    optim="adafactor",               
    logging_steps=5,
    save_strategy="no",              
    report_to="none"
)

# 5. Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

# 6. Run Training
print("Starting Biometric Training (Peter vs Jason vs Desk)...")
trainer.train()

# 7. Save
model.save_pretrained("./my_trained_model")
tokenizer.save_pretrained("./my_trained_model")
print("\nSuccess! Model saved to './my_trained_model'")

