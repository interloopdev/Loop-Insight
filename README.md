# Loop Insight — Local RAG Assistant

A local Streamlit chat application using Ollama for chat and embeddings, and ChromaDB for document retrieval.

## 1. Requirements

- Python 3.10 or newer
- Ollama installed and running
- A local chat model (default: `llama3.2:3b`)
- An embedding model: `nomic-embed-text`

Pull the models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

The chat model and embedding model have different jobs:
- `llama3.2:3b` writes the response.
- `nomic-embed-text` converts document chunks and questions into vectors for semantic search.

## 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

Windows Command Prompt:

```bat
py -m venv .venv
.venv\Scripts\activate.bat
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install Python packages

Run from the project folder:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Start the application

Make sure Ollama is running, then:

```bash
streamlit run app.py
```

Open the local address printed by Streamlit, usually http://localhost:8501.

## 5. Add documents to the knowledge base

1. Open **Knowledge base** in the left sidebar.
2. Upload PDF, DOCX, XLSX, XLSM, TXT, MD or CSV files.
3. Click **Index uploaded documents**.
4. Wait for extraction, chunking and embedding to finish.
5. Ask a question about the uploaded content in the chat.

Uploaded source files are saved in `data/documents/`. ChromaDB stores vector records in `data/chroma_db/`. Chat history is stored in `data/chats/`.

## 6. How RAG works in this project

1. `document_loader.py` extracts text from each uploaded file.
2. `split_text()` divides the text into overlapping chunks.
3. `embeddings.py` asks Ollama's `nomic-embed-text` model to create vectors.
4. `rag.py` stores chunks and vectors in ChromaDB.
5. When a user asks a question, `rag.py` embeds the question and retrieves the closest chunks.
6. `llm.py` adds those excerpts to the system prompt and streams the answer from the chat model.

## 7. Important notes and limitations

- This is a starter implementation. Test it with non-confidential sample files first.
- Scanned/image-only PDFs need OCR; this version extracts selectable PDF text only.
- Excel files are indexed as sheet rows. Very large workbooks may need sheet/range filtering.
- Re-indexing the same file creates additional chunks. This starter does not yet deduplicate or remove old versions.
- The displayed retrieval distance is a similarity-search distance, not a confidence percentage.
- RAG does not guarantee factual answers. Check important answers against the source documents.
- Do not upload confidential company data until your organization's security, retention and access-control requirements have been reviewed.
- This project does not yet connect to IBM DB2 or execute SQL. Database querying should be added as a separate, permission-controlled feature.

## 8. Troubleshooting

### Ollama connection error

Check that Ollama is running and that these commands work:

```bash
ollama list
ollama run llama3.2:3b
```

### Embedding model not found

```bash
ollama pull nomic-embed-text
```

### ChromaDB or package errors

Activate the project's virtual environment, then run:

```bash
pip install -r requirements.txt
```

If you change the embedding model after indexing documents, rebuild the vector database by clearing the contents of `data/chroma_db/` and indexing the documents again. Do this only when you are sure you no longer need the old index.
