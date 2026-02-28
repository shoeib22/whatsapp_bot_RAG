import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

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
            except json.JSONDecodeError:
                pass
            buffer = ""

print(f"Loaded {len(texts)} structured knowledge chunks")

# Create embeddings
embeddings = model.encode(texts)
embeddings = np.array(embeddings)

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

faiss.write_index(index, "vector_store/index.faiss")

print("Index built successfully.")