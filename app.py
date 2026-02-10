"""
app.py — FastAPI server for the RAG University Chatbot with Firecrawl.

How it works:
    1. On first run: Firecrawl crawls the entire university website → stored in vector DB
    2. User asks a question → search vector store for relevant chunks
    3. If no good answer → Firecrawl scrapes targeted pages live
    4. Knowledge base grows with each interaction

Usage:
    python app.py
    Open: http://localhost:8000
"""

import os
import json
import re
import hashlib
import time
import traceback
from pathlib import Path
from urllib.parse import unquote
from dotenv import load_dotenv
from openai import OpenAI
from firecrawl import FirecrawlApp
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import uvicorn

load_dotenv()

# ─── Configuration ───────────────────────────────────────────
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
FIRECRAWL_API_URL = os.getenv("FIRECRAWL_API_URL", "http://localhost:3002")
UNIVERSITY_URL = os.getenv("UNIVERSITY_URL", "https://ostimteknik.edu.tr")
CHROMA_DIR = Path("data/chroma_db")
CRAWLED_DIR = Path("data/crawled_pages")
COLLECTION_NAME = "university_pages"
TOP_K = 8
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200

# Key structural pages to crawl on startup
SEED_URLS = [
    "https://ostimteknik.edu.tr/akademik-takvim",
    "https://ostimteknik.edu.tr/akademik-kadrolarimiz",
    "https://ostimteknik.edu.tr/idari-birimler",
    "https://ostimteknik.edu.tr/organizasyon-semasi",
    "https://ostimteknik.edu.tr/iletisim",
    "https://ostimteknik.edu.tr/ulasim",
    "https://ostimteknik.edu.tr/yurt-imkanlari",
    "https://ostimteknik.edu.tr/ucretler",
]

# Key structural pages to crawl on startup
SEED_URLS = [
    "https://ostimteknik.edu.tr/akademik-takvim",
    "https://ostimteknik.edu.tr/akademik-kadrolarimiz",
    "https://ostimteknik.edu.tr/idari-birimler",
    "https://ostimteknik.edu.tr/organizasyon-semasi",
    "https://ostimteknik.edu.tr/iletisim",
    "https://ostimteknik.edu.tr/ulasim",
    "https://ostimteknik.edu.tr/yurt-imkanlari",
    "https://ostimteknik.edu.tr/ucretler",
]

SYSTEM_PROMPT = """You are a helpful university assistant for OSTİM Teknik Üniversitesi (OSTİM Technical University).

RULES:
1. Answer ONLY based on the provided context from the university website.
2. If the context contains information relevant to the question, provide a detailed answer and cite the source page.
3. If the answer is NOT in the context, say: "Bu bilgiyi mevcut verilerde bulamadım. Daha fazla bilgi için: https://ostimteknik.edu.tr"
4. NEVER make up or hallucinate information.
5. Answer in the SAME LANGUAGE the user asks in (Turkish or English).
6. Be friendly, concise, and helpful."""

# ─── Global state ────────────────────────────────────────────
openai_client = None
chroma_collection = None
firecrawl_client = None
text_splitter = None
chunk_counter = 0
site_urls = []  # Cached sitemap URLs


# ─── Lifespan (replaces deprecated on_event) ────────────────
@asynccontextmanager
async def lifespan(app):
    init_services()
    yield

app = FastAPI(title="University RAG Chatbot", lifespan=lifespan)


# ─── Initialization ─────────────────────────────────────────
def init_services():
    global openai_client, chroma_collection, firecrawl_client, text_splitter, chunk_counter, site_urls

    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not set in .env")

    openai_client = OpenAI(api_key=OPENAI_API_KEY)

    firecrawl_client = FirecrawlApp(
        api_key="no-key-needed",
        api_url=FIRECRAWL_API_URL,
    )
    print(f"🔥 Firecrawl connected at {FIRECRAWL_API_URL}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " "],
    )

    # Ensure directories exist
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    CRAWLED_DIR.mkdir(parents=True, exist_ok=True)

    # ChromaDB
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    chroma_collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    chunk_counter = chroma_collection.count()

    print(f"✅ Vector store: {chunk_counter} chunks")

    if chunk_counter == 0:
        print("📦 Empty vector store — running seed crawl of key pages...")
        try:
            do_seed_crawl()
        except Exception as e:
            print(f"⚠️  Seed crawl failed: {e}")
            traceback.print_exc()

    # Cache the sitemap for later targeted scraping
    try:
        print("📍 Caching sitemap...")
        map_result = firecrawl_client.map_url(UNIVERSITY_URL)
        if isinstance(map_result, dict):
            site_urls = map_result.get("links", map_result.get("urls", []))
        elif isinstance(map_result, list):
            site_urls = map_result
        else:
            site_urls = []
        print(f"📍 Sitemap cached: {len(site_urls)} URLs")
    except Exception as e:
        print(f"⚠️  Sitemap cache failed: {e}")
        site_urls = []


# ─── Crawl / Scrape / Embed ─────────────────────────────────

def do_seed_crawl():
    """Crawl a specific list of high-value structural pages."""
    print(f"🌱 Starting seed crawl of {len(SEED_URLS)} key pages...")
    scrape_pages(SEED_URLS)
    print("✅ Seed crawl complete!")


def scrape_pages(urls):
    """Scrape specific URLs with Firecrawl and add to vector store. Also follows PDF links."""
    global chunk_counter
    total = 0
    pdf_urls_found = []

    for url in urls:
        # Skip if already scraped
        url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
        if (CRAWLED_DIR / f"{url_hash}.json").exists():
            print(f"   ⏭️  Cached: {url[:60]}")
            continue

        try:
            # Request both markdown and links so we can find PDFs
            result = firecrawl_client.scrape_url(url, params={
                "formats": ["markdown", "links"],
                "onlyMainContent": True,
            })

            md, meta = _extract_page(result)
            if not md or len(md.strip()) < 50:
                continue

            title = meta.get("title", "Untitled")
            source = meta.get("sourceURL", meta.get("url", url))

            count = _embed_and_store(md, source, title)
            _save_page(source, title, md, meta)
            total += count
            print(f"   ✅ Scraped: {title[:50]} (+{count} chunks)")

            # Extract PDF links from the page
            links = []
            if isinstance(result, dict):
                links = result.get("links", [])
            elif hasattr(result, "links") and result.links:
                links = result.links

            # Also find PDF links in the markdown content itself
            md_pdf_links = re.findall(r'https?://[^\s\)\"\']+\.pdf[^\s\)\"\']*', md, re.IGNORECASE)
            links.extend(md_pdf_links)

            for link in links:
                if isinstance(link, str) and '.pdf' in link.lower():
                    pdf_urls_found.append(link)

        except Exception as e:
            print(f"   ⚠️  Scrape failed {url[:60]}: {e}")

    # Now scrape any PDFs we found
    if pdf_urls_found:
        # Deduplicate
        pdf_urls_found = list(dict.fromkeys(pdf_urls_found))
        print(f"   📄 Found {len(pdf_urls_found)} PDF links — scraping them...")

        for pdf_url in pdf_urls_found[:5]:  # Limit to 5 PDFs
            pdf_hash = hashlib.md5(pdf_url.encode()).hexdigest()[:10]
            if (CRAWLED_DIR / f"{pdf_hash}.json").exists():
                continue

            try:
                print(f"   📄 Scraping PDF: {pdf_url[:70]}...")
                pdf_result = firecrawl_client.scrape_url(pdf_url, params={
                    "formats": ["markdown"],
                })

                pdf_md, pdf_meta = _extract_page(pdf_result)
                if not pdf_md or len(pdf_md.strip()) < 30:
                    print(f"   ⚠️  PDF empty or too short")
                    continue

                pdf_title = pdf_meta.get("title", f"PDF: {pdf_url.split('/')[-1]}")
                pdf_source = pdf_meta.get("sourceURL", pdf_meta.get("url", pdf_url))

                count = _embed_and_store(pdf_md, pdf_source, pdf_title)
                _save_page(pdf_source, pdf_title, pdf_md, pdf_meta)
                total += count
                print(f"   📄 PDF done: {pdf_title[:50]} (+{count} chunks)")

            except Exception as e:
                print(f"   ⚠️  PDF scrape failed: {e}")

    return total


def _extract_page(page):
    """Extract markdown and metadata from a page result (dict or object)."""
    if isinstance(page, dict):
        return page.get("markdown", ""), page.get("metadata", {})
    elif hasattr(page, "markdown"):
        md = page.markdown or ""
        meta = {}
        if hasattr(page, "metadata"):
            meta = page.metadata if isinstance(page.metadata, dict) else (
                page.metadata.__dict__ if hasattr(page.metadata, "__dict__") else {}
            )
        return md, meta
    return "", {}


def _embed_and_store(markdown, url, title):
    """Chunk, embed, and add to ChromaDB."""
    global chunk_counter

    chunks = text_splitter.split_text(markdown)
    if not chunks:
        return 0

    embeddings_resp = openai_client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=chunks,
    )
    embeddings = [item.embedding for item in embeddings_resp.data]

    ids = [f"chunk_{chunk_counter + i}" for i in range(len(chunks))]
    metadatas = [{"url": url, "title": title, "chunk_index": i} for i in range(len(chunks))]

    chroma_collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )
    chunk_counter += len(chunks)
    return len(chunks)


def _save_page(url, title, markdown, metadata):
    """Save crawled page as JSON."""
    url_hash = hashlib.md5(url.encode()).hexdigest()[:10]
    filepath = CRAWLED_DIR / f"{url_hash}.json"
    if filepath.exists():
        return
    data = {
        "url": url,
        "title": title,
        "markdown": markdown,
        "metadata": {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))},
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ─── Search ──────────────────────────────────────────────────

def search_context(question, top_k=TOP_K):
    """Embed question and search ChromaDB."""
    count = chroma_collection.count()
    if count == 0:
        return [], [], 0.0

    resp = openai_client.embeddings.create(model=EMBEDDING_MODEL, input=[question])
    qvec = resp.data[0].embedding

    results = chroma_collection.query(
        query_embeddings=[qvec],
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )

    chunks, sources, seen = [], [], set()
    total_rel = 0.0

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        rel = 1 - dist
        chunks.append({"text": doc, "url": meta.get("url", ""), "title": meta.get("title", ""), "relevance": round(rel, 3)})
        total_rel += rel
        url = meta.get("url", "")
        if url and url not in seen:
            seen.add(url)
            sources.append({"url": url, "title": meta.get("title", "")})

    avg = total_rel / len(chunks) if chunks else 0.0
    return chunks, sources, avg


def find_urls_for_question(question):
    """Two-stage smart URL finder: keyword filter → LLM picks the best."""
    if not site_urls:
        return []

    # ── Stage 1: AI generates section keywords to filter the sitemap ──
    try:
        resp = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": """You are an expert on the OSTİM Technical University website structure.
Determine which sections of the website would contain the answer to the student's question.

URL PATTERNS TO KNOW:
- **Staff/People:** `/partners/`, `/akademik-kadrolarimiz`, `/organizasyon-semasi`
- **Announcements/Dates:** `/blog/` (often contains calendars/exams), `/akademik-takvim`
- **Departments:** `/akademik-idari-personel`, `/idari-birimler`

Examples:
- "Bilgi işlem daire başkanı kim?" → bilgi, islem, daire, baskan, partners, kadro, personel
- "Ekle bırak ne zaman?" → akademik, takvim, blog, duyuru, ekle, birak, tarih
- "Yaz okulu ücreti" → yaz, okul, ucret, mali, finans, duyuru
- "Rektör kim?" → rektor, yonetim, organizasyon, partners
- "Bilgisayar mühendisliği hocaları" → bilgisayar, muhendislik, akademik, kadro, partners

Return 15-20 keywords (including 'partners' or 'blog' if relevant).
Use ASCII-compatible forms: o not ö, i not ı.
Return ONLY comma-separated keywords."""},
                {"role": "user", "content": question}
            ],
            temperature=0,
            max_tokens=150,
        )
        keywords = [k.strip().lower() for k in resp.choices[0].message.content.strip().split(",") if k.strip()]
    except Exception as e:
        print(f"   ⚠️ Keyword extraction failed: {e}")
        keywords = ["duyuru", "haber", "akademik", "ogrenci", "takvim"]

    # boost key sections based on manual heuristic
    if any(x in question.lower() for x in ["kim", "hoca", "başkan", "müdür", "dekan", "who"]):
        keywords.extend(["partners", "kadro", "personel"])
    if any(x in question.lower() for x in ["ne zaman", "tarih", "saat", "takvim", "when"]):
        keywords.extend(["blog", "duyuru", "takvim"])

    print(f"   🧠 Keywords: {keywords}")

    # ── Stage 2: Filter URLs using keywords ──
    scored = []
    for url in site_urls:
        decoded = unquote(url.lower())
        normalized = decoded.replace("ö", "o").replace("ü", "u").replace("ş", "s").replace("ç", "c").replace("ğ", "g").replace("ı", "i")

        score = 0
        for kw in keywords:
            if kw in normalized:
                score += 2
            for seg in normalized.split("/"):
                clean = seg.replace("-", " ").replace("_", " ")
                if kw in clean:
                    score += 1
        
        # Boost specific valuable paths
        if "/partners/" in normalized and "partners" in keywords:
            score += 3
        if "/blog/" in normalized and "blog" in keywords:
            score += 2

        if score > 0:
            scored.append((url, score))

    scored.sort(key=lambda x: -x[1])
    filtered_urls = [u for u, s in scored[:100]]  # Keep top 100
    print(f"   🔍 Keyword filter: {len(scored)} matches, keeping top {len(filtered_urls)}")

    if not filtered_urls:
        import random
        filtered_urls = random.sample(site_urls, min(50, len(site_urls)))

    # ── Stage 3: LLM picks the best URLs from filtered list ──
    urls_text = "\n".join(filtered_urls)
    try:
        pick_resp = openai_client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": """You are a Turkish university website expert. Pick the 5-8 URLs MOST LIKELY to contain the answer.

STRATEGY:
- **People/Contact:** Prioritize `/partners/...` or `/akademik-kadrolarimiz` or `/organizasyon...`
- **Dates/Events:** Prioritize `/akademik-takvim` and recent `/blog/duyuru...` links.
- **Documents:** If the user asks for a document/pdf, pick pages likely to contain it.

Reply with ONLY the URLs, one per line."""},
                {"role": "user", "content": f"Student question: {question}\n\nCandidate URLs:\n{urls_text}"}
            ],
            temperature=0,
            max_tokens=600,
        )
        picked = [u.strip() for u in pick_resp.choices[0].message.content.strip().split("\n") if u.strip().startswith("http")]
        valid = [u for u in picked if u in filtered_urls][:8]
        print(f"   🎯 LLM picked {len(valid)} URLs")
        return valid
    except Exception as e:
        print(f"   ⚠️ LLM pick failed: {e}")
        return [u for u, s in scored[:5]]


# ─── API Endpoints ───────────────────────────────────────────

@app.post("/api/chat")
async def chat(request: Request):
    body = await request.json()
    question = body.get("question", "").strip()
    if not question:
        return JSONResponse({"error": "Question is required"}, status_code=400)

    print(f"\n💬 Question: {question}")

    async def generate():
        # 1. Always show searching status
        status = json.dumps({"type": "status", "content": "🔍 Web sitesinde arıyorum..."}, ensure_ascii=False)
        yield f"data: {status}\n\n"

        # 2. Live scrape relevant pages for this question
        try:
            target_urls = find_urls_for_question(question)
            if target_urls:
                new = scrape_pages(target_urls)
                print(f"   📥 Added {new} new chunks")
        except Exception as e:
            print(f"   ⚠️  Live scrape error: {e}")
            traceback.print_exc()

        # 3. Search vector store (now with fresh + cached data)
        chunks, sources, avg_rel = search_context(question)
        print(f"   📊 Relevance: {avg_rel:.3f} ({len(chunks)} chunks)")

        # 3. Build context
        if chunks:
            parts = [f"[Kaynak: {c['title']} — {c['url']}]\n{c['text']}" for c in chunks]
            context = "\n\n---\n\n".join(parts)
        else:
            context = "No relevant information found."

        # 4. Stream LLM answer
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context from the university website:\n\n{context}\n\n---\n\nStudent question: {question}"},
        ]

        stream = openai_client.chat.completions.create(
            model=CHAT_MODEL, messages=messages,
            temperature=0.1, max_tokens=1024, stream=True,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                d = json.dumps({"type": "token", "content": delta.content}, ensure_ascii=False)
                yield f"data: {d}\n\n"

        yield f"data: {json.dumps({'type': 'sources', 'sources': sources}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.post("/api/crawl")
async def trigger_crawl(request: Request):
    body = await request.json()
    limit = body.get("limit", 100)
    try:
        added = do_full_crawl(limit=limit)
        return {"success": True, "added_chunks": added, "total_chunks": chroma_collection.count()}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/api/sources")
async def get_sources():
    sources = []
    if CRAWLED_DIR.exists():
        for fp in sorted(CRAWLED_DIR.glob("*.json")):
            with open(fp, "r", encoding="utf-8") as f:
                p = json.load(f)
                sources.append({"url": p.get("url", ""), "title": p.get("title", "")})
    return {"sources": sources, "count": len(sources), "chunks": chroma_collection.count() if chroma_collection else 0}


@app.get("/api/stats")
async def get_stats():
    return {
        "total_chunks": chroma_collection.count() if chroma_collection else 0,
        "crawled_pages": len(list(CRAWLED_DIR.glob("*.json"))) if CRAWLED_DIR.exists() else 0,
        "sitemap_urls": len(site_urls),
        "university_url": UNIVERSITY_URL,
    }


# Serve static frontend
app.mount("/", StaticFiles(directory="static", html=True), name="static")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
