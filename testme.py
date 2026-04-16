import torch

# Create two random tensors on the GPU
x = torch.rand(5, 3).to("cuda")
y = torch.rand(5, 3).to("cuda")

# Perform an operation
z = x + y

print("Math test on GPU successful!")
print(z)


