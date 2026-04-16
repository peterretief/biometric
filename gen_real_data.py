import wikipedia
import json

# Topics the model can actually "learn" from
topics = [
    "Python (programming language)", 
    "Graphics processing unit", 
    "Machine learning", 
    "Solar System", 
    "Artificial intelligence",
    "OpenAI",
    "Linux"
]

dataset = []

for topic in topics:
    try:
        # Get a 2-sentence factual summary
        summary = wikipedia.summary(topic, sentences=2)
        dataset.append({
            "instruction": f"What is {topic}?",
            "response": summary
        })
        print(f"Successfully scraped: {topic}")
    except Exception as e:
        print(f"Skipping {topic}: {e}")

# Save as data.json (replacing your random data)
with open("data.json", "w") as f:
    json.dump(dataset, f, indent=2)

print(f"\nCreated {len(dataset)} real factual samples in data.json!")

