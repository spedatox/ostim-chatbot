"""
build_vectorstore.py — Step 2: Build ChromaDB vector store from crawled pages.

Usage:
    1. First run: python crawl_website.py
    2. Then run: python build_vectorstore.py

Reads JSON files from data/crawled_pages/ and creates embeddings in data/chroma_db/
"""

import os
import json
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb

load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
CRAWLED_DIR = Path("data/crawled_pages")
CHROMA_DIR = Path("data/chroma_db")
COLLECTION_NAME = "university_pages"

# Chunking settings
CHUNK_SIZE = 800
CHUNK_OVERLAP = 200


def load_crawled_pages():
    """Load all crawled JSON files."""
    pages = []
    for filepath in sorted(CRAWLED_DIR.glob("*.json")):
        with open(filepath, "r", encoding="utf-8") as f:
            page = json.load(f)
            if page.get("markdown") and len(page["markdown"].strip()) > 50:
                pages.append(page)
    return pages


def chunk_pages(pages):
    """Split pages into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n#### ", "\n\n", "\n", ". ", " "],
    )

    chunks = []
    for page in pages:
        text = page["markdown"]
        url = page.get("url", "unknown")
        title = page.get("title", "Untitled")

        splits = splitter.split_text(text)
        for i, chunk_text in enumerate(splits):
            chunks.append({
                "text": chunk_text,
                "url": url,
                "title": title,
                "chunk_index": i,
            })

    return chunks


def get_embeddings(texts, client):
    """Get embeddings from OpenAI in batches."""
    all_embeddings = []
    batch_size = 100  # OpenAI allows up to 2048 inputs per request

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(embeddings)
        print(f"    Embedded batch {i // batch_size + 1} ({len(all_embeddings)}/{len(texts)} chunks)")

    return all_embeddings


def main():
    print("=" * 60)
    print("🧠 Vector Store Builder")
    print("=" * 60)

    if not OPENAI_API_KEY:
        print("❌ OPENAI_API_KEY not set in .env file!")
        return

    # Load pages
    pages = load_crawled_pages()
    if not pages:
        print(f"❌ No crawled pages found in {CRAWLED_DIR}/")
        print("   Run 'python crawl_website.py' first.")
        return

    print(f"  📄 Loaded {len(pages)} pages")

    # Chunk pages
    chunks = chunk_pages(pages)
    print(f"  ✂️  Split into {len(chunks)} chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")

    # Generate embeddings
    print(f"\n⏳ Generating embeddings with {EMBEDDING_MODEL}...\n")
    client = OpenAI(api_key=OPENAI_API_KEY)

    texts = [c["text"] for c in chunks]
    embeddings = get_embeddings(texts, client)

    # Store in ChromaDB
    print(f"\n💾 Saving to ChromaDB at {CHROMA_DIR}...")
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Delete existing collection if it exists (rebuild)
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
        print("  🗑️  Deleted existing collection (rebuilding)")
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    # Add in batches
    batch_size = 500
    for i in range(0, len(chunks), batch_size):
        batch_end = min(i + batch_size, len(chunks))
        batch_chunks = chunks[i:batch_end]
        batch_embeddings = embeddings[i:batch_end]

        collection.add(
            ids=[f"chunk_{j}" for j in range(i, batch_end)],
            embeddings=batch_embeddings,
            documents=[c["text"] for c in batch_chunks],
            metadatas=[{
                "url": c["url"],
                "title": c["title"],
                "chunk_index": c["chunk_index"],
            } for c in batch_chunks],
        )

    print(f"\n{'=' * 60}")
    print(f"✅ Vector store built!")
    print(f"   Total chunks: {collection.count()}")
    print(f"   Location:     {CHROMA_DIR}")
    print(f"{'=' * 60}")
    print(f"\nNext step: python app.py")


if __name__ == "__main__":
    main()
