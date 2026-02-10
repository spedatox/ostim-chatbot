"""Analyze sitemap structure - save to file."""
from firecrawl import FirecrawlApp
from urllib.parse import urlparse, unquote
from collections import Counter

fc = FirecrawlApp(api_key="no-key-needed", api_url="http://localhost:3002")
r = fc.map_url("https://ostimteknik.edu.tr")
urls = r.get("links", r.get("urls", r)) if isinstance(r, dict) else r

with open("sitemap_analysis.txt", "w", encoding="utf-8") as f:
    f.write(f"Total URLs: {len(urls)}\n\n")

    # Group by top-level path segment
    sections = Counter()
    for u in urls:
        p = urlparse(u)
        parts = [x for x in p.path.strip("/").split("/") if x]
        if parts:
            sections[parts[0]] += 1

    f.write(f"Top-level sections ({len(sections)} unique):\n")
    for sec, cnt in sections.most_common(30):
        example = next(u for u in urls if f"/{sec}" in u)
        f.write(f"  [{cnt:4d}] /{sec}/  e.g. {example[:100]}\n")

    # Find key structural pages (not blog posts)
    f.write("\n\nKey structural pages (depth <= 2, not blog):\n")
    for u in sorted(urls):
        parts = urlparse(u).path.strip("/").split("/")
        if "/blog/" not in u and len(parts) <= 2:
            f.write(f"  {u}\n")

print("Done! Check sitemap_analysis.txt")
