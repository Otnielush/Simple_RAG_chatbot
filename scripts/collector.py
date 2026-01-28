import requests
from pathlib import Path
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
import json



# Helper to fetch raw HTML

def fetch_html(url: str):
    headers = {"User-Agent": "AI-Chatbot-Collector/1.0"}
    resp = requests.get(url, headers=headers, timeout=30)
    resp.raise_for_status()
    return resp.text

# Simple text extraction from HTML

def extract_text(html: str):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    return soup.get_text(separator="\n", strip=True)

# Chunking using LangChain splitter
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=50)


def get_chunks_url(url: str):
    html = fetch_html(url)
    text = extract_text(html)
    return splitter.split_text(text)


if __name__ == "__mein__":

    # Read URLs from file
    urls_path = Path("data/urls.json")
    urls = json.loads(urls_path.read_text(encoding="utf-8"))

    all_chunks = []
    for url in urls:
        print(f"Processing {url}")
        try:
            html = fetch_html(url)
            text = extract_text(html)
            chunks = splitter.split_text(text)
            all_chunks.extend(chunks)
        except Exception as e:
            print(f"Error processing {url}: {e}")

    # Save chunks to JSON for later import
    chunks_file = Path("data/article_chunks.json")
    chunks_file.parent.mkdir(parents=True, exist_ok=True)
    chunks_file.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(all_chunks)} chunks to {chunks_file}")