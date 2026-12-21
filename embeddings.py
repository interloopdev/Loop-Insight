"""Create text embeddings locally through Ollama."""
import ollama

EMBED_MODEL = "nomic-embed-text"


def embed_texts(texts):
    """Return one embedding vector per input text."""
    if not texts:
        return []
    response = ollama.embed(model=EMBED_MODEL, input=texts)
    vectors = response.get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise RuntimeError(
            f"Ollama returned an unexpected embedding response for {len(texts)} text(s)."
        )
    return vectors


def embed_query(text):
    return embed_texts([text])[0]
