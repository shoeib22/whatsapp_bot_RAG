import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from app.embeddings import embed_query


def retrieve(query, texts, embeddings, k=3):
    """
    Retrieve top-k relevant chunks using cosine similarity.
    """

    # Embed query
    query_vector = embed_query(query)

    # Compute similarity
    scores = cosine_similarity(query_vector, embeddings)[0]

    # Get top-k highest scores
    top_indices = np.argsort(scores)[-k:][::-1]

    return [texts[i] for i in top_indices]