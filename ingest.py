"""
חלק א': הכנת הידע (Indexing) - רץ פעם אחת, ובכל פעם שהמסמכים מתעדכנים.

מסמכים → חלוקה לפי כותרות → פיצול סעיפים ארוכים → Embedding → Chroma
(אינדקס BM25 נבנה ב-rag.py בזמן הטעינה)
"""
import re
import time
from pathlib import Path

import chromadb
import cohere

import config
from rag import with_metadata

CHARS_PER_TOKEN = 2.5   # הערכה גסה לטקסט מעורב עברית-אנגלית


def split_by_headers(text):
    """מחזיר (נתיב כותרות, טקסט) לכל סעיף. שורות # בתוך בלוק קוד אינן כותרות."""
    sections, path, lines, in_code = [], [], [], False

    def flush():
        body = "\n".join(lines).strip()
        if body:
            header = "/" + "".join(f"{title}/" for _, title in path)
            sections.append((header, body))
        lines.clear()

    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"(#{1,6})\s+(.+)", line)
        if match:
            flush()
            level = len(match.group(1))
            path[:] = [p for p in path if p[0] < level] + [(level, match.group(2).strip())]
        lines.append(line)
    flush()
    return sections


def split_long(text):
    """מפצל סעיף ארוך לפי משפטים ושורות, עם חפיפה. סעיף קצר נשאר שלם."""
    size = int(config.CHUNK_SIZE * CHARS_PER_TOKEN)
    overlap = int(config.CHUNK_OVERLAP * CHARS_PER_TOKEN)
    if len(text) <= size:
        return [text]
    pieces = []
    for p in re.split(r"(?<=[.!?\n])", text):
        pieces += [p[i:i + size] for i in range(0, len(p), size)]   # משפט ענק נחתך
    chunks, current = [], []
    for piece in pieces:
        if current and sum(map(len, current)) + len(piece) > size:
            chunks.append("".join(current).strip())
            tail = []
            for old in reversed(current):
                if sum(map(len, tail)) + len(old) > overlap:
                    break
                tail.insert(0, old)
            current = tail if sum(map(len, tail)) + len(piece) <= size else []
        current.append(piece)
    chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def load_folder(folder: str, source_label: str):
    """קורא את קבצי ה-MD מתיקייה ומחזיר קטעים עם מטא-דאטה."""
    files = sorted(Path(folder).rglob("*.md"))
    if not files:
        print(f"התיקייה {folder} ריקה או לא קיימת - מדלג")
        return []
    chunks = []
    for file in files:
        for header, body in split_by_headers(file.read_text(encoding="utf-8-sig")):
            meta = {"file_name": file.name, "header_path": header, "source_type": source_label}
            chunks += [{"text": part, "meta": meta} for part in split_long(body)]
    print(f"נטענו {len(files)} קבצים מ-{folder} ({source_label})")
    return chunks


def main():
    chunks = load_folder(config.DOCS_DIR, config.SOURCE_COURSE) + load_folder(
        config.EXTRA_DOCS_DIR, config.SOURCE_EXTRA
    )
    if not chunks:
        print("לא נמצאו קבצי MD. בדקי את התיקיות docs ו-docs_extra.")
        return
    print(f"נוצרו {len(chunks)} קטעים (Chunks)")

    co = cohere.ClientV2(api_key=config.COHERE_API_KEY)

    # מוחקים אוסף קודם כדי שהרצה חוזרת לא תכפיל קטעים
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(config.COLLECTION_NAME)

    # המפתח החינמי מוגבל ל-100,000 טוקנים בדקה, ולכן שולחים בקבוצות עם הפסקה ביניהן
    batch = config.INGEST_BATCH_NODES
    for start in range(0, len(chunks), batch):
        group = chunks[start:start + batch]
        for i in range(0, len(group), 96):   # עד 96 קטעים בכל קריאת API
            part = group[i:i + 96]
            response = co.embed(
                model=config.EMBED_MODEL,
                input_type="search_document",
                # source_type לא נכנס לווקטור
                texts=[with_metadata(c["text"], c["meta"], ("file_name", "header_path")) for c in part],
                embedding_types=["float"],
            )
            collection.add(
                ids=[str(start + i + n) for n in range(len(part))],
                documents=[c["text"] for c in part],
                metadatas=[c["meta"] for c in part],
                embeddings=response.embeddings.float_,
            )
        done = start + len(group)
        print(f"Embedding: {done}/{len(chunks)} קטעים")
        if done < len(chunks):
            print(f"   ממתין {config.INGEST_PAUSE_SECONDS} שניות (מגבלת המפתח החינמי)...")
            time.sleep(config.INGEST_PAUSE_SECONDS)

    print("✅ ההכנה הסתיימה. אפשר להריץ: streamlit run app.py")


if __name__ == "__main__":
    main()
