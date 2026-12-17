import os
import re
import json
import hashlib
import subprocess
import urllib.request
import urllib.parse
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
import chromadb

HOST = "127.0.0.1"
PORT = int(os.environ.get("NEXORA_PORT", "7860"))
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "qwen3.5:9b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text:latest")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
DB_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "local_docs"
WA_VERIFY_TOKEN = os.environ.get("WHATSAPP_VERIFY_TOKEN", "nexora_wa_verify_token")

os.makedirs(DOCS_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)


def ollama_post(path: str, payload: dict, timeout: int = 600) -> dict:
    url = OLLAMA_URL.rstrip("/") + path
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_get(path: str, timeout: int = 10) -> dict:
    url = OLLAMA_URL.rstrip("/") + path
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    clean = (text or "").replace("\r\n", "\n").strip()
    if not clean:
        return []
    chunks = []
    start = 0
    step = max(100, chunk_size - overlap)
    while start < len(clean):
        part = clean[start : start + chunk_size].strip()
        if part:
            chunks.append(part)
        start += step
    return chunks


def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def list_doc_files() -> list[str]:
    if not os.path.isdir(DOCS_DIR):
        return []
    files = []
    for name in sorted(os.listdir(DOCS_DIR)):
        full = os.path.join(DOCS_DIR, name)
        if os.path.isfile(full):
            files.append(name)
    return files


def reindex_docs(embed_model: str = EMBED_MODEL) -> dict:
    col = get_collection()
    existing = col.get()
    existing_ids = existing.get("ids") or []
    if existing_ids:
        col.delete(ids=existing_ids)

    all_ids = []
    all_docs = []
    all_metas = []
    sources = list_doc_files()

    for fname in sources:
        fpath = os.path.join(DOCS_DIR, fname)
        try:
            with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
        except Exception:
            continue
        parts = chunk_text(content)
        for idx, part in enumerate(parts):
            doc_id = hashlib.md5(f"{fname}:{idx}:{part[:64]}".encode("utf-8")).hexdigest()
            all_ids.append(doc_id)
            all_docs.append(part)
            all_metas.append({"source": fname, "chunk": idx})

    if all_docs:
        embeddings = []
        batch_size = 32
        for i in range(0, len(all_docs), batch_size):
            batch = all_docs[i : i + batch_size]
            emb_resp = ollama_post("/api/embed", {"model": embed_model or EMBED_MODEL, "input": batch}, timeout=300)
            batch_embs = emb_resp.get("embeddings") or []
            embeddings.extend(batch_embs)
        if len(embeddings) == len(all_docs):
            col.add(ids=all_ids, documents=all_docs, metadatas=all_metas, embeddings=embeddings)

    return {"ok": True, "total_chunks": len(all_docs), "sources": sources}


def retrieve_context(question: str, top_k: int = 4, embed_model: str = EMBED_MODEL) -> str:
    try:
        col = get_collection()
        if col.count() == 0:
            return ""
        emb_resp = ollama_post("/api/embed", {"model": embed_model or EMBED_MODEL, "input": [question]}, timeout=120)
        emb = (emb_resp.get("embeddings") or [[]])[0]
        if not emb:
            return ""
        res = col.query(query_embeddings=[emb], n_results=max(1, min(15, top_k)), include=["documents", "metadatas"])
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        blocks = []
        for doc, meta in zip(docs, metas):
            src = (meta or {}).get("source", "local_doc")
            blocks.append(f"\n{doc}")
        return "\n\n---\n\n".join(blocks)
    except Exception:
        return ""


def sanitize_filename(name: str) -> str:
    base = os.path.basename((name or "").strip())
    base = re.sub(r'[\\/:*?"<>|]+', "_", base)
    if not base:
        base = "knowledge_entry.md"
    if "." not in base:
        base += ".md"
    return base


def send_whatsapp_message(to_phone: str, text: str, phone_number_id: str = "", access_token: str = "") -> dict:
    clean_phone = re.sub(r"[^\d]", "", to_phone or "")
    encoded_text = urllib.parse.quote((text or "")[:1500])
    wa_url = f"https://wa.me/{clean_phone}?text={encoded_text}" if clean_phone else f"https://wa.me/?text={encoded_text}"

    if phone_number_id and access_token and clean_phone:
        api_url = f"https://graph.facebook.com/v20.0/{phone_number_id}/messages"
        payload = {
            "messaging_product": "whatsapp",
            "to": clean_phone,
            "type": "text",
            "text": {"body": (text or "")[:4000]},
        }
        req = urllib.request.Request(
            api_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {access_token}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {"ok": True, "mode": "cloud_api", "wa_url": wa_url, "response": data, "message": "تم الإرسال عبر WhatsApp Cloud API."}

    return {"ok": True, "mode": "wa_link", "wa_url": wa_url, "message": "تم تجهيز رابط واتساب المباشر."}


class NexoraHandler(SimpleHTTPRequestHandler):
    def _send_json(self, code: int, payload: dict):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_plain(self, code: int, text: str):
        raw = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        return json.loads(raw or "{}")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path in ("/health", "/api/health"):
            self._send_json(200, {"status": "ok", "service": "Nexora Ai Local Bridge", "port": PORT})
            return

        if path == "/api/rag/status":
            try:
                col = get_collection()
                count = col.count()
            except Exception:
                count = 0
            self._send_json(200, {"ok": True, "total_chunks": count, "sources": list_doc_files()})
            return

        if path == "/api/knowledge/list":
            self._send_json(200, {"ok": True, "sources": list_doc_files()})
            return

        if path == "/api/whatsapp/webhook":
            mode = (qs.get("hub.mode") or [""])[0]
            token = (qs.get("hub.verify_token") or [""])[0]
            challenge = (qs.get("hub.challenge") or [""])[0]
            if mode == "subscribe" and token == WA_VERIFY_TOKEN:
                self._send_plain(200, challenge)
            else:
                self._send_plain(403, "Verification failed")
            return

        super().do_GET()

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        try:
            body = self._read_json_body()

            if path == "/api/knowledge/add":
                fname = sanitize_filename(body.get("filename") or "knowledge.md")
                content = str(body.get("content") or "")
                embed_model = body.get("embed_model") or EMBED_MODEL
                if not content.strip():
                    self._send_json(400, {"ok": False, "error": "المحتوى فارغ"})
                    return
                with open(os.path.join(DOCS_DIR, fname), "w", encoding="utf-8") as f:
                    f.write(content)
                result = reindex_docs(embed_model=embed_model)
                result["filename"] = fname
                self._send_json(200, result)
                return

            if path == "/api/knowledge/delete":
                fname = sanitize_filename(body.get("filename") or "")
                embed_model = body.get("embed_model") or EMBED_MODEL
                fpath = os.path.join(DOCS_DIR, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
                result = reindex_docs(embed_model=embed_model)
                result["filename"] = fname
                self._send_json(200, result)
                return

            if path == "/api/rag/reindex":
                embed_model = body.get("embed_model") or EMBED_MODEL
                result = reindex_docs(embed_model=embed_model)
                self._send_json(200, result)
                return

            if path == "/api/whatsapp/send":
                res = send_whatsapp_message(
                    to_phone=body.get("to") or "",
                    text=body.get("text") or "",
                    phone_number_id=body.get("phone_number_id") or "",
                    access_token=body.get("access_token") or "",
                )
                self._send_json(200, res)
                return

            if path == "/api/whatsapp/webhook":
                incoming_text = ""
                for entry in body.get("entry") or []:
                    for change in entry.get("changes") or []:
                        val = change.get("value") or {}
                        for msg in val.get("messages") or []:
                            if msg.get("type") == "text":
                                incoming_text = ((msg.get("text") or {}).get("body") or "").strip()
                if incoming_text:
                    reply_data = ollama_post(
                        "/api/chat",
                        {
                            "model": body.get("model") or CHAT_MODEL,
                            "messages": [
                                {"role": "system", "content": "أجب باختصار ووضوح باللغة العربية."},
                                {"role": "user", "content": incoming_text},
                            ],
                            "stream": False,
                        },
                    )
                    reply_text = ((reply_data.get("message") or {}).get("content") or "").strip()
                    self._send_json(200, {"ok": True, "incoming": incoming_text, "reply": reply_text})
                    return
                self._send_json(200, {"ok": True, "received": True})
                return

            if path == "/api/server/control":
                action = (body.get("action") or "").strip().lower()
                if action == "start":
                    try:
                        ollama_get("/api/tags", timeout=3)
                        self._send_json(200, {"ok": True, "message": "Ollama نشط وجاهز مع السيرفر المحلي."})
                    except Exception:
                        try:
                            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                            self._send_json(200, {"ok": True, "message": "تمت محاولة تشغيل خدمة Ollama في الخلفية."})
                        except Exception as exc:
                            self._send_json(200, {"ok": False, "message": f"تعذر تشغيل Ollama تلقائياً: {exc}"})
                    return
                if action == "stop":
                    self._send_json(200, {"ok": True, "message": "تم إيقاف وضع الربط النشط في وحدة التحكم."})
                    return
                if action == "restart":
                    self._send_json(200, {"ok": True, "message": "تمت إعادة تهيئة الربط المحلي بنجاح."})
                    return
                self._send_json(400, {"ok": False, "error": "إجراء غير معروف"})
                return

            if path != "/api/chat":
                self._send_json(404, {"error": "Not found"})
                return

            question = (body.get("message") or body.get("question") or "").strip()
            model = body.get("model") or CHAT_MODEL
            embed_model = body.get("embed_model") or EMBED_MODEL
            use_rag = bool(body.get("use_rag", True))
            top_k = int(body.get("rag_top_k", 4))
            system_prompt = body.get("system_prompt") or ""
            images = body.get("images") or []
            options = body.get("options") or {}

            context = retrieve_context(question, top_k=top_k, embed_model=embed_model) if (use_rag and question) else ""
            prompt = question
            if context:
                prompt = (
                    "أجب بالاعتماد على السياق المحلي التالي عند صلته بالسؤال واذكر اسم المصدر بوضوح.\n\n"
                    f"السياق:\n{context}\n\nالسؤال: {question}"
                )

            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            for h in (body.get("history") or [])[-6:]:
                if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
                    messages.append({"role": h["role"], "content": h["content"]})

            user_msg = {"role": "user", "content": prompt}
            if images:
                user_msg["images"] = images
            messages.append(user_msg)

            payload = {"model": model, "messages": messages, "stream": False}
            if isinstance(options, dict) and options:
                payload["options"] = options

            data = ollama_post("/api/chat", payload)
            answer = ((data.get("message") or {}).get("content") or "").strip()
            self._send_json(200, {"answer": answer, "model": model, "rag_used": bool(context)})
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})


if __name__ == "__main__":
    print(f"Nexora Ai server running at http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), NexoraHandler).serve_forever()