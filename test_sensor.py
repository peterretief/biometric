import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel

model_path = "./my_trained_model"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = GPT2Tokenizer.from_pretrained(model_path)
model = GPT2LMHeadModel.from_pretrained(model_path).to(device)

def identify_user(nx, ny, nz, mx, my, mz):
    prompt = (f"Instruction: Sensor Profile: "
              f"Noise[X={round(nx,4)}, Y={round(ny,4)}, Z={round(nz,4)}] "
              f"Mean[X={round(mx,2)}, Y={round(my,2)}, Z={round(mz,2)}]\n"
              f"Response:")
    
    inputs = tokenizer.encode(prompt, return_tensors="pt").to(device)
    
    outputs = model.generate(
        inputs, 
        max_new_tokens=15, 
        pad_token_id=tokenizer.eos_token_id,
        do_sample=False
    )
    
    # Fixed: decode returns a string, we force it to just in case
    full_text = str(tokenizer.decode(outputs[0], skip_special_tokens=True))
    
    if "Response:" in full_text:
        return full_text.split("Response:")[-1].strip()
    return full_text

# --- TEST ---
print("Testing Desk...")
print("Result:", identify_user(0.001, 0.001, 0.001, 45.0, -12.0, 10.0))

print("\nTesting Peter-like numbers...")
print("Result:", identify_user(0.35, 0.28, 0.41, 42.5, -10.2, 8.5))

print("\nTesting Jason-like numbers...")
print("Result:", identify_user(0.38, 0.31, 0.45, 38.0, -15.5, 12.0))

