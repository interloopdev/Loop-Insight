
"""Document indexing and retrieval using Ollama embeddings + ChromaDB."""

from pathlib import Path
import hashlib

import chromadb

from document_loader import load_document, split_text
from embeddings import embed_query, embed_texts


BASE_DIR = Path(__file__).parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "loop_insight_documents"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TOP_K = 3
BATCH_SIZE = 16


def _collection():
    """Create or retrieve the persistent ChromaDB collection."""

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(paths):
    """
    Extract, split, embed and store documents.

    Existing indexed records for the same file path
    are replaced to prevent duplicate indexing.
    """

    collection = _collection()
    total = 0

    for path in paths:

        path = Path(path)

        if not path.exists() or not path.is_file():
            continue

        source_name = path.name
        source_path = str(path.resolve())

        print(f"Indexing document: {source_name}")

        # Load document text
        text = load_document(path)

        # Split document into chunks
        chunks = split_text(
            text,
            CHUNK_SIZE,
            CHUNK_OVERLAP,
        )

        if not chunks:
            continue

        # Remove previous records for this exact file
        collection.delete(
            where={"source_path": source_path}
        )

        # Process chunks in smaller batches
        for batch_start in range(0, len(chunks), BATCH_SIZE):

            batch = chunks[
                batch_start:batch_start + BATCH_SIZE
            ]

            # Generate embeddings
            vectors = embed_texts(batch)

            # Generate stable IDs
            ids = [
                hashlib.sha256(
                    (
                        source_path
                        + str(batch_start + index)
                        + document
                    ).encode("utf-8")
                ).hexdigest()
                for index, document in enumerate(batch)
            ]

            # Store document metadata
            metadatas = [
                {
                    "source": source_name,
                    "source_path": source_path,
                    "chunk": batch_start + index,
                }
                for index in range(len(batch))
            ]

            # Save or update records
            collection.upsert(
                ids=ids,
                documents=batch,
                embeddings=vectors,
                metadatas=metadatas,
            )

            total += len(batch)

        print(
            f"Indexed {len(chunks)} chunks from {source_name}"
        )

    return total


def retrieve_context(question, top_k=TOP_K):
    """
    Retrieve relevant document excerpts using semantic search.
    Returns formatted context and source filenames.
    """

    collection = _collection()

    if not question or not question.strip():
        return "", []

    if collection.count() == 0:
        return "", []

    # Limit retrieval to a small number of chunks
    top_k = max(1, min(int(top_k), 5))

    # Generate question embedding
    vector = embed_query(question)

    # Search ChromaDB
    result = collection.query(
        query_embeddings=[vector],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]

    context_parts = []
    sources = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances,
    ):

        if not document:
            continue

        source = metadata.get(
            "source",
            "Unknown file",
        )

        chunk = metadata.get(
            "chunk",
            "?",
        )

        sources.append(source)

        context_parts.append(
            f"[Source: {source}, "
            f"Chunk: {chunk}, "
            f"Distance: {distance:.3f}]\n"
            f"{document}"
        )

    context = "\n\n---\n\n".join(context_parts)

    return context, sorted(set(sources))


def list_indexed_sources():
    """Return unique indexed source filenames."""

    collection = _collection()

    if collection.count() == 0:
        return []

    result = collection.get(
        include=["metadatas"]
    )

    names = {
        metadata.get("source", "Unknown file")
        for metadata in (result.get("metadatas") or [])
    }

    return sorted(names)
