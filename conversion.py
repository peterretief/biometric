import pandas as pd
import json
import os

def generate_sensor_training_data():
    training_data = []
    
    # List of your files and their specific labels
    files_to_process = [
        ('desk.csv', 'on a stationary desk'),
        ('peter.csv', 'being held by Peter'),
        ('jason.csv', 'being held by Jason')
    ]
    
    for file_path, label in files_to_process:
        if not os.path.exists(file_path):
            print(f"Warning: {file_path} not found. Skipping...")
            continue

        print(f"Processing {file_path}...")
        df = pd.read_csv(file_path)
        
        # 100 rows = ~2 seconds of data
        chunk_size = 100 
        
        for i in range(0, len(df) - chunk_size, chunk_size):
            chunk = df.iloc[i : i + chunk_size]
            
            # Calculate Noise (Standard Deviation)
            nx, ny, nz = chunk['Bx'].std(), chunk['By'].std(), chunk['Bz'].std()
            
            # Calculate Mean (Average tilt/position)
            # This helps distinguish between Peter's grip and Jason's grip
            mx, my, mz = chunk['Bx'].mean(), chunk['By'].mean(), chunk['Bz'].mean()
            
            # Create a more detailed instruction
            instruction = (f"Sensor Profile: "
                           f"Noise[X={round(nx,4)}, Y={round(ny,4)}, Z={round(nz,4)}] "
                           f"Mean[X={round(mx,2)}, Y={round(my,2)}, Z={round(mz,2)}]")
            
            training_data.append({
                "instruction": instruction,
                "response": f"The device is {label}."
            })
            
    return training_data

# Run and Save
final_dataset = generate_sensor_training_data()

if final_dataset:
    with open("data.json", "w") as f:
        json.dump(final_dataset, f, indent=2)
    print(f"\nSuccess! Created {len(final_dataset)} samples for Peter, Jason, and the Desk.")

