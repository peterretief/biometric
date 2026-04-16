
import json
import random

def generate_llm_dataset(num_samples=10):
    topics = ["Biology", "Space", "Geography", "Technology", "Art", "Mathematics"]
    fact_pool = {
        "Biology": ["DNA is a double helix.", "Octopuses have three hearts."],
        "Space": ["Jupiter has 95 moons.", "Neutron stars are incredibly dense."],
        "Geography": ["The Nile is the longest river.", "Canada has the most lakes."],
        "Technology": ["Ada Lovelace was the first programmer.", "Qubits are used in quantum computing."],
        "Art": ["Leonardo da Vinci painted the Mona Lisa.", "Picasso co-founded Cubism."],
        "Mathematics": ["Pi is an irrational number.", "Zero was invented in India."]
    }

    dataset = []
    for _ in range(num_samples):
        topic = random.choice(topics)
        dataset.append({
            "prompt": f"Tell me a fact about {topic}.",
            "completion": random.choice(fact_pool[topic])
        })
    return dataset

# Generate 50 samples and save to a file
data = generate_llm_dataset(50)
with open("train_data.json", "w") as f:
    json.dump(data, f, indent=2)

