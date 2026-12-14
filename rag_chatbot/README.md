# RAG AI Chatbot (Gemini)

Existing context-window chatbot + RAG. The bot now answers from YOUR documents.

## How it works
1. Documents in `documents/` (.txt, .md, .pdf) are split into chunks
2. Each chunk is embedded with `gemini-embedding-001`
3. For every question, the top 4 similar chunks are retrieved (cosine similarity)
4. Chunks + chat history go to Gemini, which answers from them

## Run locally
    pip install -r requirements.txt
    cp .env.example .env      # put your GEMINI_API_KEY inside
    python main.py

## Run in Google Colab
Open `ai_chatbot_rag.ipynb`, add `GEMINI_API_KEY` in Colab Secrets, run all cells.

## Try these with the sample doc
- What are the working hours?
- How many casual leaves do I get?
- (follow-up) Can I carry them forward?

Add your own files to `documents/` and re-run to chat with them.
Tune CHUNK_SIZE, CHUNK_OVERLAP, TOP_K in `rag_core.py`.
