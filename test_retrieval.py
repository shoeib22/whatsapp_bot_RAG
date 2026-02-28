import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("BAAI/bge-base-en")

texts = []

with open("data/faq.txt", "r") as f:
    buffer = ""
    brace_count = 0

    for line in f:
        brace_count += line.count("{")
        brace_count -= line.count("}")
        buffer += line

        if brace_count == 0 and buffer.strip():
            try:
                data = json.loads(buffer)
                full_text = f"{data.get('title', '')}. {data.get('content', '')}"
                texts.append(full_text)
            except:
                pass
            buffer = ""

print(f"Loaded {len(texts)} chunks")

# Create embeddings
embeddings = model.encode(texts)

query = "Do I need internet for remote control?"
query_embedding = model.encode([query])

# Cosine similarity
scores = cosine_similarity(query_embedding, embeddings)[0]

top_k = 3
top_indices = np.argsort(scores)[-top_k:][::-1]

print("\nTop Retrieved Chunks:\n")
for idx in top_indices:
    print(texts[idx])
    print("------")