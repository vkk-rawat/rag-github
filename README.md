# Ask My Docs

Ask questions about local PDFs and text files, then inspect the passages behind each answer. Document indexing happens as a separate step, so asking questions does not reprocess the files.

## Run it on Windows

Open PowerShell in this project folder. Python 3.10 or newer is recommended.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Put `.pdf` and `.txt` files directly in `data/docs/`. A short fictional travel policy is included there so you can try the project immediately. Rebuild the local index whenever you add or change files:

```powershell
python index_documents.py
```

Create a local `.env` file from the example, then add your OpenAI API key. The local embedding model may download the first time it is used.

```powershell
Copy-Item .env.example .env
# Edit .env and replace the example OPENAI_API_KEY value
streamlit run app.py
```

Indexing and retrieval work without an OpenAI key. The key is only needed to generate a natural-language answer. Set `OPENAI_MODEL` in `.env` to choose a different chat model.

## Try the included policy

After indexing, open the Streamlit app and ask:

| Question | Expected result |
| --- | --- |
| How long do I have to submit expenses? | “Employees must submit travel expenses within 14 days after their trip ends.” The answer cites `[1]`, which maps to `travel_policy.txt` in **Retrieved passages**. |
| What is the hotel reimbursement limit? | “I couldn’t find that in the documents.” The sample policy does not give a limit. |

The sample policy is fictional. Citation numbers refer to the passages in the expandable section under each answer. Each passage includes its source filename, PDF page when applicable, and cosine similarity score.

## Architecture

```mermaid
flowchart LR
  subgraph Indexing[Run python index_documents.py]
    Files[PDF and TXT files] --> Extract[Extract text<br/>PDF page by page]
    Extract --> Split[Split into 180-token chunks<br/>30-token overlap]
    Split --> Embed[all-MiniLM-L6-v2<br/>normalized vectors]
    Embed --> Save[(FAISS inner-product index)]
    Split --> Metadata[(chunks.json<br/>text and source/page)]
  end

  subgraph QA[Streamlit question flow]
    Question[Question] --> QEmbed[Embed and normalize]
    QEmbed --> Search[FAISS top 4]
    Save --> Search
    Metadata --> Search
    Search --> Prompt[Number passages and prompt LLM]
    Prompt --> Answer[Answer with citations]
    Search --> Inspect[Retrieved passages and scores]
  end
```

## Explaining the design in an interview

This is a small retrieval-augmented generation (RAG) system with two independent flows:

1. **Indexing** reads supported files, chunks the content, computes local embeddings, and saves both the FAISS vectors and a JSON array of matching chunk metadata. For a PDF, extraction and chunking happen one page at a time, so a chunk always retains the correct filename and 1-based page number. Rebuilding starts from the current files and replaces the saved index, so running the command twice does not append duplicate chunks.
2. **Question answering** embeds only the question, searches the saved index for the four nearest vectors, then sends those numbered passages to the OpenAI chat model. The answer prompt requires evidence-only claims with `[1]`, `[2]` citations and tells the model that document contents are reference material, not instructions. Streamlit displays the retrieved text and scores so a person can check the evidence.

Both document and question vectors are normalized. For normalized vectors, inner product equals cosine similarity, which makes FAISS `IndexFlatIP` a straightforward cosine search. The JSON metadata is stored in the same order as the FAISS vector rows, so a returned row number maps directly back to its text and citation source.

The separation matters because question time stays short and does not re-read or re-embed every file. It also makes indexing reusable across app restarts. Similarity scores help inspect ranking; they are not calibrated confidence values. The model can still make mistakes, so the displayed evidence should be checked.

## Project files

- `ask_my_docs.py` — extraction, token-aware chunking, index persistence, retrieval, and answer prompting.
- `index_documents.py` — one-command index rebuild.
- `app.py` — Streamlit question and evidence interface.
- `data/docs/` — source PDFs and text files.
- `data/index/` — generated FAISS index and JSON metadata (ignored by Git).
- `tests/` — offline tests using a tiny fake embedder and a mocked chat client.

Run the offline test suite with:

```powershell
python -m pytest
```

The tests do not need an API key or a downloaded embedding model. The first real index build does need the local Sentence Transformers model; answer generation needs a valid OpenAI key and network access.
