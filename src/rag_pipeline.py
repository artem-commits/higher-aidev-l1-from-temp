"""
RAG по справке Яндекс Метрики с классовой архитектурой.
"""

from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass
import re
from rank_bm25 import BM25Okapi
from openai import OpenAI

# Цена в курсе: 0,1 ₽ за 1000 токенов (вход + выход).
PRICE_PER_1K_RUB = 0.1

# Путь до выгрузки документации Яндекс Метрики
DEFAULT_DOCS_DIR = Path(os.getenv('METRIKA_DOCS_PATH', 'data/docs'))

# Служебные слова для очистки запроса перед BM25.
QUERY_STOPWORDS = frozenset(
    {
        "и",
        "в",
        "на",
        "по",
        "для",
        "а",
        "с",
        "к",
        "из",
        "не",
        "у",
        "или",
        "это",
        "что",
        "как",
        "где",
        "такое",
    }
)

# Тестовые вопросы для smoke test
GOLDEN_QA = [
    {
        'id': 'q1',
        'question': 'Куда поставить код счётчика Яндекс Метрики?',
        'relevant_paths': [
            'ru/troubleshooting/install-tag.md',
            'ru/general/creating-counter.md',
            'ru/quick-start.md',
            'ru/code/install',
        ],
    },
    {
        'id': 'q2',
        'question': 'Как проверить, что счётчик установлен корректно?',
        'relevant_paths': [
            'ru/general/check-counter.md',
            'ru/troubleshooting/install-tag.md',
            'ru/quick-start.md',
        ],
    },
    {
        'id': 'q3',
        'question': 'Что такое Вебвизор?',
        'relevant_paths': ['ru/webvisor', 'ru/general/counter-webvisor.md'],
    },
    {
        'id': 'q4',
        'question': 'Как создать цель в Метрике?',
        'relevant_paths': [
            'ru/general/goal',
            'ru/general/choose-goal.md',
            'ru/simple-goal',
            'ru/integrated-goal',
            'ru/general/goals.md',
        ],
    },
    {
        'id': 'q5',
        'question': 'Почему в отчётах нет данных после установки счётчика?',
        'relevant_paths': [
            'ru/troubleshooting',
            'ru/general/check-counter.md',
            'ru/general/sources-qanda.md',
        ],
    },
]

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-я0-9_]+")


def normalize(text: str) -> str:
    """Приводим к нижнему регистру и заменяем ё на е."""
    return text.lower().replace("ё", "е")


def tokenize(text: str) -> list[str]:
    """Разбиваем текст на токены (буквы, цифры, подчеркивания)."""
    return TOKEN_RE.findall(normalize(text))


def split_into_chunks(text: str, max_len: int = 4000) -> list[str]:
    """
    Режем текст примерно по max_len символов:
    1. Сначала по пустым строкам (абзацам).
    2. Слишком длинные абзацы режем по длине.
    """
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_len:
            if current:
                chunks.append(current)
                current = ""

            for i in range(0, len(para), max_len):
                chunks.append(para[i : i + max_len])
            continue

        if current and len(current) + len(para) + 2 > max_len:
            chunks.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para

    if current:
        chunks.append(current)

    return chunks


def parse_markdown_file(file_path: Path, docs_root: Path, chunk_size: int) -> list[dict]:
    """Читаем один .md файл и возвращаем список фрагментов."""
    raw = file_path.read_text(encoding="utf-8", errors="ignore")
    rel_path = file_path.relative_to(docs_root).as_posix()

    title = ""
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            break

    chunks = split_into_chunks(raw, max_len=chunk_size)
    return [{"path": rel_path, "title": title, "text": chunk} for chunk in chunks]


def clean_query_tokens(question: str) -> list[str]:
    """
    Токенизируем вопрос и убираем стоп-слова из QUERY_STOPWORDS.
    """
    tokens = tokenize(question)
    filtered = [t for t in tokens if t not in QUERY_STOPWORDS]
    return filtered if filtered else tokens


def metadata_bonus(
    query_tokens: set[str], chunk: dict, bonus_per_match: float = 2.0
) -> float:
    """
    Бонус за пересечение токенов запроса с токенами path и title.
    Считаем пересечение отдельно по path и по title, суммируем.
    """
    path_tokens = set(tokenize(chunk["path"]))
    title_tokens = set(tokenize(chunk["title"]))
    path_matches = len(query_tokens & path_tokens)
    title_matches = len(query_tokens & title_tokens)
    return (path_matches + title_matches) * bonus_per_match


def precision_at_k(retrieved_paths: list[str], relevant_paths: set[str], k: int) -> float:
    """
    Precision@k для оценки качества retrieval.
    
    Найденный путь засчитывается, если он:
    - точно совпадает с relevant_path, ИЛИ
    - является его префиксом (ru/webvisor → ru/webvisor/info.md)
    
    Args:
        retrieved_paths: Список путей из sources (например, ['ru/webvisor/info.md', 'ru/quick-start.md'])
        relevant_paths: Множество релевантных путей (например, {'ru/webvisor', 'ru/general/counter-webvisor.md'})
        k: Количество top результатов для оценки
    
    Returns:
        float в [0, 1] — доля релевантных среди top-k
    """
    top_k = retrieved_paths[:k]
    if not top_k:
        return 0.0
    
    def is_hit(path: str) -> bool:
        """Проверяет, что path релевантен (точное совпадение или префикс)."""
        return any(
            path == r or path.startswith(r.rstrip('/') + '/')
            for r in relevant_paths
        )
    
    hits = sum(1 for p in top_k if is_hit(p))
    return hits / min(k, len(top_k))


@dataclass
class RagConfig:
    """Конфигурация RAG pipeline."""
    chunk_size: int = 4000
    top_k: int = 3


SYSTEM_INSTRUCTIONS = (
    "Ты - ассистент сервиса Яндекс Метрики, который отвечает на вопросы только по предоставленному CONTEXT. "
    "Правила:\n"
    "1. Используй исключительно информацию из блоков CONTEXT. "
    "Не привлекай внешние знания и не додумывай факты.\n"
    "2. Если в CONTEXT нет ответа на вопрос, честно скажи об этом "
    "(например: 'В предоставленном контексте нет информации для ответа на этот вопрос'). "
    "Не пытайся угадать.\n"
    "3. В конце ответа обязательно укажи источники (path), на которые ты опирался, "
    "в формате: 'Источники: ru/webvisor/info.md, ru/general/counter-webvisor.md'.\n"
    "4. Отвечай по существу, кратко и по-русски."
)

class MetrikaRAG:
    """RAG для справки Яндекс Метрики (BM25 + metadata boost)."""
    
    def __init__(self, docs_dir: Path = DEFAULT_DOCS_DIR, config: RagConfig | None = None):
        """
        Args:
            docs_dir: Путь до документации (metrica-docs-snapshot/docs)
            config: Конфигурация (chunk_size, top_k)
        """
        self.docs_dir = docs_dir
        self.config = config or RagConfig()
        self._index: list[dict] = []
        self._bm25: BM25Okapi | None = None
    
    def _build(self) -> "MetrikaRAG":
        """Строит BM25-индекс по всем *.md в docs_dir."""
        all_chunks: list[dict] = []
        if self.docs_dir.exists():
            for md_file in sorted(self.docs_dir.rglob("*.md")):
                all_chunks.extend(
                    parse_markdown_file(md_file, self.docs_dir, self.config.chunk_size)
                )

        corpus_tokens: list[list[str]] = []
        for chunk in all_chunks:
            tokens = tokenize(chunk["text"] + " " + chunk["title"])
            chunk["tokens"] = tokens
            corpus_tokens.append(tokens)

        self._index = all_chunks
        self._bm25 = BM25Okapi(corpus_tokens) if corpus_tokens else None
        return self
    
    @classmethod
    def index_docs(cls, docs_dir: Path, config: RagConfig | None = None) -> 'MetrikaRAG':
        """
        Офлайн-индексация документации.
        
        1. Рекурсивно читает все *.md файлы из docs_dir
        2. Разбивает на чанки (по абзацам, max chunk_size символов)
        3. Строит BM25 индекс
        
        Args:
            docs_dir: Путь до документации
            config: Конфигурация
        
        Returns:
            Проиндексированный MetrikaRAG
        """
        
        return cls(docs_dir=docs_dir, config=config)._build()
    
    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Поиск top-k релевантных чанков.
        
        1. BM25 ранжирование по тексту чанка
        2. Бонус за совпадение токенов query с path и title
        3. Дедупликация по path (берем лучший чанк на документ)
        
        Args:
            query: Вопрос пользователя
            top_k: Количество результатов (default: self.config.top_k)
        
        Returns:
            list[dict] с полями: path, title, text, score
        """
        if self._bm25 is None and not self._index:
            self._build()
        
        k = top_k if top_k is not None else self.config.top_k
        if not self._index or self._bm25 is None:
            return []
        
        query_tokens = clean_query_tokens(query)
        if not query_tokens:
            return []
        
        scores = self._bm25.get_scores(query_tokens)
        query_set = set(query_tokens)
        final_scores = [
            float(score) + metadata_bonus(query_set, chunk)
            for score, chunk in zip(scores, self._index)
        ]
        
        ranked = sorted(range(len(self._index)), key=lambda i: final_scores[i], reverse=True)
        
        results: list[dict] = []
        seen_paths: set[str] = set()
        for idx in ranked:
            if final_scores[idx] <= 0:
                break
            chunk = self._index[idx]
            if chunk["path"] in seen_paths:
                continue
            seen_paths.add(chunk["path"])
            results.append(
                {
                    "path": chunk["path"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "score": final_scores[idx]
                }
            )
            if len(results) >= k:
                break
            
        return results

    def _build_prompt(self, query: str, chunks: list[dict]) -> str:
        if not chunks:
            context_block = "CONTEXT:\n(контекст не найден)"
        else:
            parts = ["CONTEXT:"]
            for i, ch in enumerate(chunks, start=1):
                parts.append(f"[{i}] path={ch['path']}\n{ch['text'].strip()}")
            context_block = "\n\n".join(parts)
        return f"{context_block}\n\nQUESTION:\n{query.strip()}"

    def generate(self, query: str, top_k: int | None = None) -> dict:
        """
        Полный RAG: Retrieval + Augmentation + Generation.
        
        1. retrieve(query, top_k) → chunks
        2. Собрать промпт: system + CONTEXT (chunks) + QUESTION
        3. Вызвать LLM (OpenAI-совместимый клиент)
        4. Вернуть answer, sources (пути), cost_rub
        
        Args:
            query: Вопрос пользователя
            top_k: Количество источников
        
        Returns:
            {
                'answer': str,           # Ответ модели
                'sources': list[str],    # Пути файлов (top-k)
                'cost_rub': float        # Стоимость запроса
            }
        """
        chunks = self.retrieve(query, top_k=top_k)
        sources = [c["path"] for c in chunks]
        user_prompt = self._build_prompt(query, chunks)
        
        api_key = os.getenv("LLM_API_KEY", "")
        base_url = os.getenv("LLM_BASE_URL", "https://llm.api.cloud.yandex.net/v1")
        model = os.getenv("LLM_MODEL", "")
        
        client = OpenAI(api_key=api_key, base_url=base_url)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0,
            max_tokens=1500,
        )

        answer = (response.choices[0].message.content or "").strip()
        if not answer:
            answer = "Не удалось получить ответ по предоставленному контексту."

        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0
        cost_rub = round((prompt_tokens + completion_tokens) / 1000 * PRICE_PER_1K_RUB, 4)

        return {"answer": answer, "sources": sources, "cost_rub": cost_rub}


def ask(question: str) -> dict:
    """
    Отвечает на вопрос по документации Яндекс Метрики. 
    Представление в виде функции для удобства.
    """
    rag = MetrikaRAG.index_docs(DEFAULT_DOCS_DIR, RagConfig(top_k=3))
    return rag.generate(question, top_k=3)
    