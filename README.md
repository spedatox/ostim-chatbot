# OSTİM Technical University — AI Assistant 🤖🎓

A comprehensive RAG (Retrieval-Augmented Generation) chatbot for OSTİM Technical University, capable of **crawling the university website**, **understanding complex queries**, and providing **accurate, cited answers** — including real-time data from announcements and calendars.

Built with **FastAPI**, **Firecrawl (Self-Hosted)**, **ChromaDB**, and **OpenAI**.

![OSTİM AI Assistant](https://ostimteknik.edu.tr/images/ostim-logo.png) *(Replace with actual screenshot)*

## ✨ Key Features

- **🧠 Hybrid Search Strategy**:
  - **Seed Crawl**: Automatically crawls key structural pages (Academic Calendar, Staff, Departments) on startup to ensure core knowledge.
  - **Smart Discovery**: Uses LLM reasoning to identify relevant sections (e.g., "ekle bırak" -> `/akademik-takvim`, `/ogrenci-isleri`) instead of fragile keyword matching.
  - **PDF Support**: Automatically finds and scrapes PDF content (like academic calendars and regulations) linked within pages.
  
- **🚀 Self-Hosted Firecrawl**: 
  - Runs entirely locally via Docker.
  - No external Firecrawl API key required.
  - Handles complex JS-rendered pages and PDF extraction.

- **💬 Premium Chat UI**:
  - Gemini-style interface with dark mode.
  - Real-time streaming responses.
  - **Citation handling**: Every answer links back to the source URL.
  - **Search status**: Shows users when it's browsing the web vs. answering from memory.

- **⚡ Modern Tech Stack**:
  - **Backend**: FastAPI, Uvicorn, Python 3.11+
  - **Vector Store**: ChromaDB (persistent local storage)
  - **LLM**: GPT-4o-mini (for fast, accurate synthesis)
  - **Embeddings**: text-embedding-3-small

## 🛠️ Installation & Setup

### Prerequisites

- **Docker Desktop** (for running Firecrawl locally)
- **Python 3.10+**
- **OpenAI API Key** (for embeddings and chat generation)

### 1. Start Self-Hosted Firecrawl

This project uses a local instance of Firecrawl to avoid API limits and costs.

```bash
git clone https://github.com/mendableai/firecrawl
cd firecrawl
docker compose up -d
```
*Wait for it to be ready at `http://localhost:3002`.*

### 2. Clone the Chatbot

```bash
git clone https://github.com/spedatox/ostim-chatbot
cd ostim-chatbot
```

### 3. Setup Python Environment

```bash
python -m venv venv
# Windows
.\venv\Scripts\activate
# Mac/Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 4. Configure Environment

Rename `.env.example` to `.env` and add your OpenAI API key:

```ini
OPENAI_API_KEY=sk-your-key-here
FIRECRAWL_API_URL=http://localhost:3002
UNIVERSITY_URL=https://ostimteknik.edu.tr
```

### 5. Run the Chatbot

```bash
python app.py
```

- The app will start at `http://localhost:8000`.
- **First Run**: It will automatically perform a **Seed Crawl** of key pages (Calendar, Staff, etc.). accessible in the terminal logs.

## 🏗️ Architecture

```mermaid
graph TD
    User[User Question] --> API[FastAPI Backend]
    API --> Search{Data in Vector Store?}
    
    Search -->|Yes| RAG[Generate Answer]
    Search -->|No / Low Confidence| SmartCrawl[Smart URL Discovery]
    
    SmartCrawl -->|LLM Reasoning| Filter[Filter 2000+ URLs]
    Filter -->|Scrape| Firecrawl[Self-Hosted Firecrawl]
    Firecrawl -->|Extract Text/PDF| Embed[Embed & Store]
    
    Embed --> Chroma[ChromaDB]
    Chroma --> RAG
    RAG --> UI[Chat Interface]
```

## 🧩 Project Structure

- `app.py`: Main FastAPI application, RAG logic, and crawling orchestration.
- `static/`: Frontend assets (index.html, style.css, app.js).
- `data/`: Local storage for ChromaDB and cached crawled pages (gitignored).
- `analyze_sitemap.py`: Utility to analyze the university sitemap structure.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

MIT License.
