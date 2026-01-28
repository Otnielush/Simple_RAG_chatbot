from pathlib import Path
from kb_chroma import KnowledgeBase
from collector import get_chunks_url
from tqdm import tqdm



if __name__ == "__main__":

    # Load URLs from a plain text file (one URL per line)
    url_file = Path("../docs/urls.txt")
    if not url_file.exists():
        raise FileNotFoundError(f"{url_file} not found. Put one URL per line.")
    urls = [line.strip() for line in url_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Add to Chroma DB
    kb = KnowledgeBase()
    t_chunks = 0
    for url in tqdm(urls):
        chunks = get_chunks_url(url)
        kb.add_chunks(chunks)
        t_chunks += len(chunks)
    print(f"Added {t_chunks} chunks to the knowledge base.")

