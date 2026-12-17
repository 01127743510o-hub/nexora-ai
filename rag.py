import os
import json
import urllib.request
import chromadb

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text:latest")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:9b")
DOCS_DIR = "./docs"
DB_DIR = "./chroma_db"
COLLECTION_NAME = "local_docs"
QUESTION_FILE = "./question.txt"
ANSWER_FILE = "./answer.txt"


def ollama_post(path: str, payload: dict) -> dict:
    url = OLLAMA_URL.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    data = ollama_post("/api/embed", {"model": EMBED_MODEL, "input": texts})
    if "embeddings" in data and data["embeddings"]:
        return data["embeddings"]
    raise RuntimeError(f"Unexpected /api/embed response: {data}")


def ingest_docs(collection) -> int:
    if not os.path.isdir(DOCS_DIR):
        os.makedirs(DOCS_DIR, exist_ok=True)
        return 0

    existing = collection.get(include=["metadatas"])
    existing_ids = set(existing.get("ids", []))

    total_added = 0
    for root, _, files in os.walk(DOCS_DIR):
        for fname in sorted(files):
            if not fname.lower().endswith((".txt", ".md", ".log", ".py", ".json", ".csv")):
                continue
            fpath = os.path.join(root, fname)
            rel_path = os.path.relpath(fpath, ".").replace("\\", "/")
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()

            chunks = chunk_text(content)
            new_ids, new_docs, new_metas = [], [], []
            for idx, ch in enumerate(chunks):
                doc_id = f"{rel_path}::chunk_{idx}"
                if doc_id not in existing_ids:
                    new_ids.append(doc_id)
                    new_docs.append(ch)
                    new_metas.append({"source": rel_path, "chunk": idx})

            if new_ids:
                embeddings = embed_texts(new_docs)
                collection.add(
                    ids=new_ids,
                    documents=new_docs,
                    metadatas=new_metas,
                    embeddings=embeddings,
                )
                total_added += len(new_ids)

    return total_added


def ask(collection, question: str) -> str:
    q_emb = embed_texts([question])[0]
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=4,
        include=["documents", "metadatas"],
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    if not docs:
        return "No relevant context found in docs."

    context_blocks = []
    for doc, meta in zip(docs, metas):
        src = meta.get("source", "unknown")
        context_blocks.append(f"\n{doc}")
    context = "\n\n---\n\n".join(context_blocks)

    prompt = (
        "Answer the question using ONLY the provided context. "
        "If the answer is not in the context, state clearly that it is not available in the documents. "
        "Mention the source name(s) and reply in the same language as the user's question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    data = ollama_post("/api/chat", {
        "model": CHAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    })
    return data["message"]["content"]


def run_from_file(collection) -> None:
    if not os.path.exists(QUESTION_FILE):
        with open(QUESTION_FILE, "w", encoding="utf-8") as f:
            f.write("لخص محتوى الملفات الموجودة باللغة العربية\n")
        print(f"Created {QUESTION_FILE}. Write your question inside it and re-run with --file.")
        return

    with open(QUESTION_FILE, "r", encoding="utf-8", errors="replace") as f:
        question = f.read().strip()

    if not question:
        print(f"{QUESTION_FILE} is empty. Write a question inside it first.")
        return

    answer = ask(collection, question)
    with open(ANSWER_FILE, "w", encoding="utf-8") as f:
        f.write(f"Question:\n{question}\n\nAnswer:\n{answer}\n")
    print(f"Saved answer to {ANSWER_FILE}")


if __name__ == "__main__":
    import sys

    client = chromadb.PersistentClient(path=DB_DIR)
    col = client.get_or_create_collection(name=COLLECTION_NAME)
    count = ingest_docs(col)
    print(f"Indexed {count} chunks from {DOCS_DIR} (total in db: {col.count()})")

    if "--file" in sys.argv:
        run_from_file(col)
    else:
        while True:
            q = input("\nAsk a question (or type 'exit' to quit): ").strip()
            if not q or q.lower() in ("exit", "quit"):
                break
            print("\nAnswer:\n" + ask(col, q))
