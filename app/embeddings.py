from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-base-en")

def embed_texts(texts):
    return model.encode(texts)

def embed_query(query):
    return model.encode([query])  # MUST be list