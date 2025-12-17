from sentence_transformers import SentenceTransformer

# Load model once at startup (important for performance)
model = SentenceTransformer("all-MiniLM-L6-v2")


def embed_text(texts):
    """
    Convert a list of strings into embedding vectors
    """
    return model.encode(texts)
