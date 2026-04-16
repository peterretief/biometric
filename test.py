import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

# 1. Load the model you saved at the end of train.py
model_path = "./my_trained_model"
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path).to("cuda")

def ask_model(instruction):
    # Format the prompt exactly like the training data
    prompt = f"Instruction: {instruction}\nResponse:"
    
    # Tokenize and move to GPU
    inputs = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
    
    # Generate an answer
    outputs = model.generate(
        inputs, 
        max_length=50, 
        num_return_sequences=1,
        no_repeat_ngram_size=2,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Decode and print
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\n--- Output ---\n{text}")

# 2. Try it out!
query = "What is Python?"
ask_model(query)
