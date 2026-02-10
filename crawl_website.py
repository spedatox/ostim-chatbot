"""
crawl_website.py — Step 1: Crawl the university website using self-hosted Firecrawl.

Prerequisites:
    1. Install Docker Desktop: https://www.docker.com/products/docker-desktop/
    2. Start Firecrawl:
         cd firecrawl
         docker compose build
         docker compose up -d
    3. Wait ~60s for containers to start

Usage:
    python crawl_website.py

Saves crawled pages as JSON files to data/crawled_pages/
"""

import os
import json
import time
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from firecrawl import FirecrawlApp

load_dotenv()

# Configuration
FIRECRAWL_API_URL = os.getenv("FIRECRAWL_API_URL", "http://localhost:3002")
UNIVERSITY_URL = os.getenv("UNIVERSITY_URL", "https://ostimteknik.edu.tr")
CRAWL_LIMIT = int(os.getenv("CRAWL_LIMIT", "100"))
OUTPUT_DIR = Path("data/crawled_pages")


def main():
    print("=" * 60)
    print("🔥 University Website Crawler (Firecrawl Self-Hosted)")
    print("=" * 60)
    print(f"  Target URL:  {UNIVERSITY_URL}")
    print(f"  Firecrawl:   {FIRECRAWL_API_URL}")
    print(f"  Page Limit:  {CRAWL_LIMIT}")
    print(f"  Output Dir:  {OUTPUT_DIR}")
    print("=" * 60)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize Firecrawl client pointing to self-hosted instance
    firecrawl = FirecrawlApp(
        api_key="no-key-needed",  # Self-hosted doesn't require a key
        api_url=FIRECRAWL_API_URL,
    )

    print("\n⏳ Starting crawl... This may take a few minutes.\n")
    start_time = time.time()

    try:
        # Crawl the website using crawl_url (firecrawl-py v1.x API)
        result = firecrawl.crawl_url(
            UNIVERSITY_URL,
            params={
                "limit": CRAWL_LIMIT,
                "scrapeOptions": {
                    "formats": ["markdown"],
                    "onlyMainContent": True,
                },
            },
            poll_interval=5,
        )
    except Exception as e:
        print(f"❌ Crawl failed: {e}")
        print("\nMake sure:")
        print("  1. Docker Desktop is installed and running")
        print("  2. Firecrawl is started: cd firecrawl && docker compose up -d")
        print("  3. Wait ~60s for containers to boot")
        print(f"  4. Test: curl http://localhost:3002")
        return

    elapsed = time.time() - start_time

    # Process and save results
    pages = result.data if hasattr(result, "data") else result.get("data", [])

    if not pages:
        print("⚠️  No pages were crawled. Check the URL and try again.")
        return

    saved_count = 0
    for page in pages:
        # Extract content — handle both object and dict responses
        if hasattr(page, "markdown"):
            markdown = page.markdown
            metadata = page.metadata.__dict__ if hasattr(page.metadata, "__dict__") else {}
        elif isinstance(page, dict):
            markdown = page.get("markdown", "")
            metadata = page.get("metadata", {})
        else:
            continue

        if not markdown or len(markdown.strip()) < 50:
            continue  # Skip nearly empty pages

        source_url = metadata.get("sourceURL", metadata.get("source_url", metadata.get("url", "unknown")))
        title = metadata.get("title", "Untitled")

        # Create a unique filename from the URL
        url_hash = hashlib.md5(source_url.encode()).hexdigest()[:10]
        filename = f"{url_hash}.json"

        page_data = {
            "url": source_url,
            "title": title,
            "markdown": markdown,
            "metadata": {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))},
        }

        filepath = OUTPUT_DIR / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(page_data, f, ensure_ascii=False, indent=2)

        saved_count += 1
        print(f"  ✅ [{saved_count}] {title[:60]} — {source_url}")

    print(f"\n{'=' * 60}")
    print(f"✅ Crawl complete!")
    print(f"   Pages saved: {saved_count}")
    print(f"   Time taken:  {elapsed:.1f}s")
    print(f"   Output dir:  {OUTPUT_DIR}")
    print(f"{'=' * 60}")
    print(f"\nNext step: python build_vectorstore.py")


if __name__ == "__main__":
    main()
