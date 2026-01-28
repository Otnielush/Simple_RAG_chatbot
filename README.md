## Approach & Architecture

The system follows a classic retrieval‑augmented generation pipeline:

1. **Data ingestion** – A scraper fetches the specified automotive review articles and splits them into manageable text chunks.
2. **Embedding** – Each chunk is converted into a vector via either the Ollama or OpenAI embedding API. The vector is stored in a persistent ChromaDB collection.
3. **Querying** – When a user asks a question, the system generates an embedding for the query and performs a similarity search to retrieve the most relevant chunks.
4. **Prompt engineering** – The retrieved context is inserted into a prompt template that instructs the LLM to answer based on the provided material, reducing hallucination.
5. **Serving** – A Flask API exposes the `/ask` endpoint and serves a lightweight HTML page. Responses are rendered as Markdown‑converted HTML for rich formatting.

This design keeps the knowledge base and LLM separate, making it easy to swap models or update the dataset without re‑training.

---
## Install
```commandline
pip install -r requirements.txt
```
## Parsing urls
```commandline
python scripts/add_to_kb.py
```
    Using local ollama model
    100%|██████████| 8/8 [00:22<00:00, 2.82s/it]
    Added 136 chunks to the knowledge base.

---
## Run server
```commandline
python app.py
```
![example](./images/img.png)