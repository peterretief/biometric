import json
import random

subjects = ["Python", "The GTX 1050", "Machine Learning", "Space", "Cooking"]
verbs = ["is powerful", "is interesting", "takes practice", "is vast", "is a tool"]
facts = ["It helps you build AI.", "It runs on your local GPU.", "It requires a lot of data.", "It changes every day.", "It's used by professionals."]

dataset = []
for _ in range(150): # 150 samples
    s = random.choice(subjects)
    v = random.choice(verbs)
    f = random.choice(facts)
    dataset.append({
        "instruction": f"Tell me about {s}.",
        "response": f"{s} {v}. {f}"
    })

with open("data.json", "w") as f:
    json.dump(dataset, f, indent=2)

print("Created 150 new training samples in data.json!")

