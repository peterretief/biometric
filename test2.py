import torch
import pandas as pd
import random
from transformers import GPT2Tokenizer, GPT2LMHeadModel

model_path = "./my_trained_model"
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path).to(device)

def test_from_file(file_path):
    df = pd.read_csv(file_path)
    # Pick a random starting point
    start = random.randint(0, len(df) - 100)
    chunk = df.iloc[start : start + 100]
    
    nx, ny, nz = chunk['Bx'].std(), chunk['By'].std(), chunk['Bz'].std()
    mx, my, mz = chunk['Bx'].mean(), chunk['By'].mean(), chunk['Bz'].mean()
    
    prompt = (f"Instruction: Sensor Profile: "
              f"Noise[X={round(nx,4)}, Y={round(ny,4)}, Z={round(nz,4)}] "
              f"Mean[X={round(mx,2)}, Y={round(my,2)}, Z={round(mz,2)}]\n"
              f"Response:")
    
    # Correctly handle inputs and attention mask
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    outputs = model.generate(
        inputs["input_ids"], 
        attention_mask=inputs["attention_mask"],
        max_new_tokens=15, 
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Fix: Ensure we decode just the first item in the batch
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    if "Response:" in full_text:
        answer = full_text.split("Response:")[-1].strip()
    else:
        answer = full_text
        
    print(f"Testing {file_path} -> Model says: {answer}")

# Run the real tests
print("--- Results ---")
test_from_file('desk.csv')
test_from_file('peter.csv')
test_from_file('jason.csv')
test_from_file('newjason.csv')
test_from_file('newpeter.csv')

