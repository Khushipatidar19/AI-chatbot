import faiss
import numpy as np

def store_embeddings(embeddings):

    embeddings = np.asarray(embeddings, dtype=np.float32)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    return index

def search_query(
    query_embedding,
    index,
    k=3
):

    query_embedding = np.asarray(query_embedding, dtype=np.float32)
    distances, indices = index.search(
        query_embedding,
        k
    )

    return indices