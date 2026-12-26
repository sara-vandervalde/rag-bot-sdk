"""
חלק ב': מענה לשאלה (Query) - רץ בכל שאלה.

שאלה → Embedding (search_query) → חיפוש היברידי (וקטורי + BM25) → Top-4 → פרומפט → LLM → תשובה
(ללא הרחבת שאלה - לפי ההחלטה)
"""
import bm25s
import chromadb
import cohere

import config

# הודעת System - הוראות קבועות. מודלים נותנים להוראות מערכת משקל רב יותר מאשר לתוכן בהודעת המשתמש.
SYSTEM_PROMPT = """אתה עוזר שעונה על שאלות בנושא DevOps אך ורק על סמך הקטעים שתקבל.

כלל עליון - אסור להמציא:
- כל עובדה, הסבר, דוגמה, השוואה או משל בתשובה חייבים להופיע בקטעים.
- אל תשתמש בידע הכללי שלך כמקור תוכן, גם אם אתה יודע את התשובה.
- גם כשמבקשים "דוגמה", "פישוט", "הסבר נוסף" או "משל" - אל תמציא.
  אם אין דוגמה בקטעים, כתוב: "אין דוגמה לכך בחומר." והצג רק את מה שכן מופיע בקטעים.
- מותר לנסח מחדש ולפשט את הניסוח של מה שכתוב בקטעים, בלי להוסיף תוכן חדש.
- אם התשובה לא נמצאת בקטעים כלל, כתוב: "לא מצאתי מידע על כך בחומר."

ציון מקור - חובה:
- לכל קטע יש שדה source_type: "חומר הקורס" (חומר המרצה) או "חומר משלים" (לא מהמרצה).
- אם התשובה מבוססת על "חומר משלים", פתח בשורה:
  "⚠️ תשובה זו מבוססת על חומר משלים, ולא על חומר המרצה."
- אם התשובה משלבת את שני הסוגים, ציין איזה חלק הגיע מחומר משלים.
- אם בקטע מופיע שהסעיף לא נבדק מול מקור רשמי, ציין זאת בתשובה.

שפה: ענה בעברית. השאר מונחים טכניים, פקודות וקוד באנגלית."""

# הודעת המשתמש - הקטעים והשאלה. תזכורת קצרה בסוף, כי מודלים "זוכרים" טוב יותר את מה שקראו אחרון.
USER_TEMPLATE = """--- קטעים ---
{context}
--- סוף הקטעים ---

שאלה: {question}

(תזכורת: ענה רק ממה שכתוב בקטעים. בלי דוגמאות או מידע שאינם בקטעים.)"""


def with_metadata(text, meta, keys=("file_name", "header_path", "source_type")):
    """מצרף לקטע את המטא-דאטה שלו, כטקסט."""
    header = "\n".join(f"{k}: {meta[k]}" for k in keys)
    return f"{header}\n\n{text}"


class RAGEngine:
    def __init__(self):
        self.cohere = cohere.ClientV2(api_key=config.COHERE_API_KEY)

        # טעינת Chroma הקיים (לא בונים מחדש - זה תפקיד ingest.py)
        client = chromadb.PersistentClient(path=config.CHROMA_DIR)
        self.collection = client.get_collection(config.COLLECTION_NAME)

        # אינדקס BM25 נבנה בזיכרון מהקטעים השמורים (מהיר, בלי API)
        data = self.collection.get(include=["documents", "metadatas"])
        self.chunks = {
            i: {"text": t, "meta": m}
            for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])
        }
        self.ids = data["ids"]
        corpus = [with_metadata(c["text"], c["meta"]) for c in self.chunks.values()]
        self.bm25 = bm25s.BM25()
        self.bm25.index(bm25s.tokenize(corpus, show_progress=False), show_progress=False)

        if config.LLM_PROVIDER == "groq":
            from groq import Groq
            self.groq = Groq(api_key=config.GROQ_API_KEY)

    def _vector_search(self, question):
        response = self.cohere.embed(
            model=config.EMBED_MODEL,
            input_type="search_query",   # שאלה, לא מסמך
            texts=[question],
            embedding_types=["float"],
        )
        result = self.collection.query(
            query_embeddings=response.embeddings.float_,
            n_results=min(config.TOP_K, len(self.ids)),
        )
        return result["ids"][0]

    def _keyword_search(self, question):
        tokens = bm25s.tokenize([question], return_ids=False, show_progress=False)
        if not tokens[0]:
            return []
        indexes, scores = self.bm25.retrieve(
            tokens, k=min(config.TOP_K, len(self.ids)), show_progress=False
        )
        # ציון 0 = אין אף מילה משותפת
        return [self.ids[i] for i, s in zip(indexes[0], scores[0]) if s > 0]

    def retrieve(self, question):
        """Reciprocal Rank Fusion: קטע שמדורג גבוה בשני החיפושים מקבל ציון גבוה."""
        scores = {}
        for ranking in (self._vector_search(question), self._keyword_search(question)):
            for rank, chunk_id in enumerate(ranking):
                scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)
        top = sorted(scores, key=scores.get, reverse=True)[: config.TOP_K]
        return [{**self.chunks[i], "score": scores[i]} for i in top]

    def _generate(self, messages):
        if config.LLM_PROVIDER == "groq":
            response = self.groq.chat.completions.create(
                model=config.LLM_MODEL, messages=messages, temperature=0
            )
            return response.choices[0].message.content
        response = self.cohere.chat(model=config.LLM_MODEL, messages=messages, temperature=0)
        return "".join(part.text for part in response.message.content if part.type == "text")

    def ask(self, question: str):
        chunks = self.retrieve(question)
        context = "\n\n---\n\n".join(with_metadata(c["text"], c["meta"]) for c in chunks)
        answer = self._generate(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question)},
            ]
        )
        # מחזירים גם את הקטעים - כדי לאבחן: "האם הקטע הנכון נמצא?"
        return answer, chunks
