import os
import argparse
from pathlib import Path
from typing import List, Tuple, Optional
from tqdm import tqdm

os.environ["ANONYMIZED_TELEMETRY"] = "FALSE"
os.environ["POSTHOG_DISABLED"] = "1"

# Splitter & Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# Vector store (Chroma)
import chromadb
from chromadb.config import Settings

# File readers
import pypdf
import docx
import openpyxl
from pptx import Presentation

# Optional: OpenAI for generation
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    try:
        from openai import OpenAI
        openai_client = OpenAI()
    except Exception:
        openai_client = None
        print("Eror dibagian ini")
else:
    openai_client = None

SUPPORTED_EXTS = {".txt", ".md", ".pdf", ".docx", ".pptx", ".xlsx"}


# ----------------------- File Readers -----------------------

def read_txt_md(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: Path) -> str:
    text = []
    with open(path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)


def read_docx(path: Path) -> str:
    d = docx.Document(str(path))
    return "\n".join([p.text for p in d.paragraphs])


def read_pptx(path: Path) -> str:
    prs = Presentation(str(path))
    slides_text = []
    for i, slide in enumerate(prs.slides):
        box_text = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                box_text.append(shape.text)
        slides_text.append(f"[Slide {i+1}]\n" + "\n".join(box_text))
    return "\n\n".join(slides_text)


def read_xlsx(path: Path) -> str:
    wb = openpyxl.load_workbook(str(path), data_only=True)
    out = []
    for ws in wb.worksheets:
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = ["" if c is None else str(c) for c in row]
            rows.append("\t".join(cells))
        out.append(f"[Sheet: {ws.title}]\n" + "\n".join(rows))
    return "\n\n".join(out)


def read_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".txt", ".md"}:
        return read_txt_md(path)
    if ext == ".pdf":
        return read_pdf(path)
    if ext == ".docx":
        return read_docx(path)
    if ext == ".pptx":
        return read_pptx(path)
    if ext == ".xlsx":
        return read_xlsx(path)
    raise ValueError(f"Unsupported file: {path}")


def iter_files(root: Path):
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            yield p


# ----------------------- Chunking -----------------------

def chunk_text(text: str, source: str, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    metadatas = [{"source": source, "chunk_index": i} for i in range(len(chunks))]
    return chunks, metadatas


# ----------------------- Embedding -----------------------

class LocalEmbedder:
    def __init__(self, model_name="all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


# ----------------------- Chroma Client Helper -----------------------

def make_chroma_client(persist_dir: str):
    """
    Coba pakai API 0.5.x terlebih dahulu, fallback ke 0.4.x jika perlu.
    Return: (client, api_version_str)
    """
    # Coba API 0.5.x
    try:
        client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(allow_reset=False, anonymized_telemetry=False),
        )
        _ = client.heartbeat()  # sanity check
        return client, "0.5"
    except Exception:
        pass

    # Fallback API 0.4.x
    try:
        client = chromadb.Client(
            Settings(
                chroma_db_impl="duckdb+parquet",
                persist_directory=persist_dir,
                anonymized_telemetry=False,
            )
        )
        _ = client.heartbeat()
        return client, "0.4"
    except Exception as e:
        raise RuntimeError(f"Gagal inisialisasi Chroma client: {e}")


# ----------------------- RAG Pipeline -----------------------

class RAGPipeline:
    def __init__(
        self,
        persist_dir="db",
        collection_name="docs",
        chunk_size=1000,
        chunk_overlap=200,
        embed_model="all-MiniLM-L6-v2",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.embedder = LocalEmbedder(embed_model)
        self.client, self._api_ver = make_chroma_client(persist_dir)

        # get_or_create_collection signature sama untuk 0.4/0.5 (metadata aman)
        self.col = self.client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    def index_directory(self, data_dir: str):
        paths = list(iter_files(Path(data_dir)))
        if not paths:
            print("No files found.")
            return

        doc_ids, documents, metadatas = [], [], []

        for p in tqdm(paths, desc="Reading & chunking"):
            try:
                text = read_file(p).strip()
                if not text:
                    continue
                chunks, metas = chunk_text(
                    text,
                    source=str(p),
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
                base = p.stem
                ids = [
                    f"{base}-{i}-{abs(hash(str(p)) % 10_000_000)}"
                    for i in range(len(chunks))
                ]
                doc_ids.extend(ids)
                documents.extend(chunks)
                metadatas.extend(metas)
            except Exception as e:
                print(f"[WARN] {p}: {e}")

        if not documents:
            print("Tidak ada teks yang bisa diindeks dari file-file tersebut.")
            return

        # embeddings
        print("Embedding...")
        embeddings = self.embedder.embed(documents)

        # upsert
        print("Upserting to Chroma...")
        self.col.upsert(
            ids=doc_ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        print(f"Indexed {len(documents)} chunks from {len(paths)} files.")

    def retrieve(self, query: str, k=5, source_contains: Optional[str] = None) -> List[Tuple[str, dict]]:
        # Embedding query
        q_emb = self.embedder.embed([query])[0]

        res = self.col.query(
            query_embeddings=[q_emb],
            n_results=max(1, k),
            include=["documents", "metadatas", "distances"],
        )

        docs: List[Tuple[str, dict]] = []
        if not res or not res.get("ids") or not res["ids"][0]:
            return docs

        for i in range(len(res["ids"][0])):
            docs.append((res["documents"][0][i], res["metadatas"][0][i]))

        # Filter berdasarkan sumber bila diminta
        if source_contains:
            needle = source_contains.lower()
            docs = [d for d in docs if needle in (d[1].get("source") or "").lower()]

        return docs

    def answer(self, query: str, k=5, source_contains: Optional[str] = None) -> str:
        # retrieve top-k
        ctx = self.retrieve(query, k=k, source_contains=source_contains)
        if not ctx:
            if source_contains:
                return f"⚠️ Tidak ada hasil untuk filter sumber '{source_contains}'. Coba perbesar k, atau hapus filter."
            return "⚠️ Tidak ada hasil yang cocok. Pastikan sudah melakukan indexing dan folder data/ tidak kosong."

        context_text = "\n\n".join(
            [f"[{c[1].get('source')}#{c[1].get('chunk_index')}] {c[0]}" for c in ctx]
        )

        if openai_client and OPENAI_API_KEY:
            try:
                prompt = (
                    "You are a helpful assistant. Use the provided context to answer the question. "
                    "If the answer is not in the context, say you don't know.\n\n"
                    f"Context:\n{context_text}\n\n"
                    f"Question: {query}\nAnswer:"
                )
                resp = openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.2,
                )
                return resp.choices[0].message.content.strip()
            except Exception as e:
                return f"⚠️ Gagal memanggil OpenAI API: {e}\n\nBerikut konteks top-{k}:\n{context_text}"

        # fallback: tampilkan ringkas konteks top-k
        header = "🔍 Top-k hasil (mode lokal, tanpa LLM):\n"
        bullets = []
        for i, (txt, meta) in enumerate(ctx, 1):
            src = meta.get("source")
            idx = meta.get("chunk_index")
            preview = (txt or "")[:300].replace("\n", " ")
            bullets.append(f"{i}. {src}#{idx}: {preview}...")
        return header + "\n".join(bullets)


# ----------------------- CLI -----------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data", help="Folder dokumen")
    parser.add_argument("--db", default="db", help="Folder ChromaDB")
    parser.add_argument("--collection", default="enterprise_docs", help="Nama koleksi")
    parser.add_argument("--index", action="store_true", help="Jalankan indexing")
    parser.add_argument("--query", type=str, help="Pertanyaan untuk retrieval/QA")
    parser.add_argument("--k", type=int, default=5, help="Top-k hasil retrieval")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--chunk_overlap", type=int, default=200)
    parser.add_argument("--source_contains", type=str, default=None,
                        help="Filter hasil berdasarkan substring pada metadata 'source' (mis. 'Kandidat ADS')")
    args = parser.parse_args()

    # Pastikan folder data/db ada
    Path(args.data).mkdir(parents=True, exist_ok=True)
    Path(args.db).mkdir(parents=True, exist_ok=True)

    rag = RAGPipeline(
        persist_dir=args.db,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    if args.index:
        rag.index_directory(args.data)

    if args.query:
        ans = rag.answer(args.query, k=args.k, source_contains=args.source_contains)
        print("\n=== ANSWER ===\n")
        print(ans)
    elif not args.index:
        # Tidak ada perintah apapun
        print(
            "Tidak ada aksi. Contoh:\n"
            "  python main.py --index --data data --db db --collection enterprise_docs\n"
            "  python main.py --query \"kebijakan cuti tahunan\" --k 4 --source_contains \"Kandidat ADS\"\n"
        )


if __name__ == "__main__":
    main()
