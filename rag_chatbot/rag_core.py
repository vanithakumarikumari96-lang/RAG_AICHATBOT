"""RAG core: load documents -> chunk -> embed -> retrieve -> answer with Gemini."""
import os
import glob
import numpy as np
from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
MAX_HISTORY_MESSAGES = 12
CHUNK_SIZE = 800      # characters per chunk
CHUNK_OVERLAP = 150   # characters shared between chunks
TOP_K = 4             # chunks retrieved per question

SYSTEM_INSTRUCTION = """
You are a helpful AI chatbot.
Answer using the provided CONTEXT from the documents whenever it is relevant.
If the answer is not in the context, say you could not find it in the documents,
and then you may answer from general knowledge, clearly saying so.
Remember previous conversation and understand follow-up questions.
Give clear and simple answers.
"""


# ---------- 1. Load documents ----------
def load_documents(folder="documents"):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*"))):
        ext = os.path.splitext(path)[1].lower()
        text = ""
        if ext in (".txt", ".md"):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == ".pdf":
            from pypdf import PdfReader
            text = "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)
        if text.strip():
            docs.append((os.path.basename(path), text))
    return docs


# ---------- 2. Chunking ----------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    text = text.strip()
    while start < len(text):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


# ---------- 3. Embeddings ----------
def embed_texts(client, texts, task_type):
    vectors = []
    for i in range(0, len(texts), 50):  # batch to stay within API limits
        batch = texts[i:i + 50]
        res = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        vectors.extend(e.values for e in res.embeddings)
    arr = np.array(vectors, dtype="float32")
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)  # normalise for cosine


class RAGChatbot:
    def __init__(self, api_key, docs_folder="documents"):
        self.client = genai.Client(api_key=api_key)
        self.chat_history = []
        self.chunks, self.sources, self.matrix = [], [], None
        self.build_index(docs_folder)

    # ---------- 4. Build vector index ----------
    def build_index(self, docs_folder):
        docs = load_documents(docs_folder)
        if not docs:
            print(f"No documents found in '{docs_folder}'. Add .txt/.md/.pdf files.")
            return
        for name, text in docs:
            for c in chunk_text(text):
                self.chunks.append(c)
                self.sources.append(name)
        self.matrix = embed_texts(self.client, self.chunks, "RETRIEVAL_DOCUMENT")
        print(f"Indexed {len(docs)} document(s) into {len(self.chunks)} chunks.")

    # ---------- 5. Retrieve ----------
    def retrieve(self, query, k=TOP_K):
        if self.matrix is None:
            return []
        q = embed_texts(self.client, [query], "RETRIEVAL_QUERY")[0]
        scores = self.matrix @ q
        top = np.argsort(scores)[::-1][:k]
        return [(self.sources[i], self.chunks[i], float(scores[i])) for i in top]

    # ---------- 6. Chat with context ----------
    def ask(self, user_message, show_sources=True):
        # Use previous user question too, so follow-ups like "what about Saturday?" retrieve well
        prev = [m for m in self.chat_history if m.role == "user"]
        query = (prev[-1].parts[0].text + " " + user_message) if prev else user_message
        hits = self.retrieve(query)

        context = "\n\n".join(f"[{src}]\n{txt}" for src, txt, _ in hits) or "(no documents loaded)"
        augmented = f"CONTEXT:\n{context}\n\nQUESTION: {user_message}"

        response = self.client.models.generate_content(
            model=CHAT_MODEL,
            contents=self.chat_history + [
                types.Content(role="user", parts=[types.Part(text=augmented)])
            ],
            config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
        )
        answer = response.text

        # Save only the plain question in history (keeps the context window small)
        self.chat_history.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
        self.chat_history.append(types.Content(role="model", parts=[types.Part(text=answer)]))
        while len(self.chat_history) > MAX_HISTORY_MESSAGES:
            self.chat_history.pop(0)

        if show_sources and hits:
            answer += "\n\n(Sources: " + ", ".join(sorted({s for s, _, _ in hits})) + ")"
        return answer
