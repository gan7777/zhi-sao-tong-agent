"""混合检索：BM25（关键词）+ 向量（语义），用 RRF 融合。

为什么要有它：
    纯向量检索对"专有名词/型号/参数"这类词不敏感——`X 系列`、`橡胶滚刷` 被
    编码成语义后，与"哪个系列有自动集尘"这种问法的相似度未必排得进前 3。
    评测里 6 条"部分正确"的多跳题（如"自动集尘哪些系列有"要同时命中 X/S/C 三档）
    根因就是这个：k=3 时另一档的片段没被召回。

实现要点：
    - BM25 语料直接从 Chroma 现有 chunk 构建，不额外存一份数据，避免两套数据不同步
    - 该索引懒加载 + 按 collection.count() 失效，知识库更新后自动重建
    - 融合用 RRF（Reciprocal Rank Fusion），不用加权分数相加：
      BM25 分数和余弦距离量纲不同，直接加权要调参，RRF 只看名次，免调参也稳
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import jieba
from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from util.logger_handler import logger

# 停用词只做最小集：中文虚词 + 疑问词，避免把"哪些/怎么/多少"这类噪声算进 BM25
_STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "有", "我", "你", "他", "它", "们",
    "吗", "呢", "吧", "啊", "呀", "么", "什么", "怎么", "怎样", "如何", "哪些",
    "哪个", "多少", "为什么", "可以", "能", "要", "会", "就", "都", "也", "还",
    "这个", "那个", "一下", "请问", "你们", "我们",
}


def tokenize(text: str) -> list[str]:
    """jieba 搜索引擎模式：会把长词再切出短词（'橡胶滚刷' -> '橡胶'/'滚刷'），
    对 BM25 这种靠词面匹配的打分更友好。"""
    words = jieba.lcut_for_search(text.lower())
    return [w.strip() for w in words if w.strip() and w.strip() not in _STOPWORDS]


class HybridRetriever:
    """向量 + BM25 双路召回，RRF 融合后取 top-k。

    参数：
        vector_store: langchain_chroma.Chroma 实例（复用已有 collection）
        k:            最终返回条数（与原来 config 里的 k 保持一致，便于横向对比）
        pool:         每一路各自召回多少条进融合池。太小融合没意义，太大会引入噪声
        rrf_k:        RRF 平滑常数，论文取 60，作用是压住头部名次的绝对优势
    """

    def __init__(self, vector_store, k: int = 3, pool: int = 10, rrf_k: int = 60):
        self.vector_store = vector_store
        self.k = k
        self.pool = max(pool, k)
        self.rrf_k = rrf_k
        self._bm25 = None
        self._corpus_docs = []
        self._corpus_size = -1

    # ---------------- BM25 索引 ----------------
    def _ensure_bm25(self):
        """按 collection 的实际条数决定要不要重建。知识库新增文档后 count 变化，
        下一次检索会自动重建，不需要手动刷新。"""
        try:
            size = self.vector_store._collection.count()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[混合检索] 读取 collection 数量失败，退化为纯向量检索：{e}")
            return False

        if size == 0:
            return False
        if self._bm25 is not None and size == self._corpus_size:
            return True

        data = self.vector_store.get(include=["documents", "metadatas"])
        docs, metas = data.get("documents") or [], data.get("metadatas") or []
        corpus, keep = [], []
        for text, meta in zip(docs, metas):
            if not text:
                continue
            tokens = tokenize(text)
            if not tokens:
                continue
            corpus.append(tokens)
            keep.append(Document(page_content=text, metadata=meta or {}))

        if not corpus:
            return False

        self._bm25 = BM25Okapi(corpus)
        self._corpus_docs = keep
        self._corpus_size = size
        logger.info(f"[混合检索] BM25 索引已构建，{len(keep)} 个 chunk")
        return True

    # ---------------- 两路召回 ----------------
    def _vector_recall(self, query: str) -> list[Document]:
        try:
            return self.vector_store.similarity_search(query, k=self.pool)
        except Exception as e:  # noqa: BLE001
            logger.error(f"[混合检索] 向量召回失败：{e}")
            return []

    def _bm25_recall(self, query: str) -> list[Document]:
        if not self._ensure_bm25():
            return []
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        # 只取分数 > 0 的，避免把完全不相关的 chunk 也塞进融合池
        ranked = sorted(
            ((i, s) for i, s in enumerate(scores) if s > 0),
            key=lambda x: x[1], reverse=True,
        )[: self.pool]
        return [self._corpus_docs[i] for i, _ in ranked]

    # ---------------- RRF 融合 ----------------
    @staticmethod
    def _key(doc: Document) -> tuple:
        # 同一 chunk 可能两路都召回，用内容前缀 + 来源去重
        return (doc.metadata.get("source", ""), doc.page_content[:80])

    def invoke(self, query: str) -> list[Document]:
        vec_docs = self._vector_recall(query)
        bm25_docs = self._bm25_recall(query)

        scores: dict[tuple, float] = {}
        store: dict[tuple, Document] = {}
        for docs in (vec_docs, bm25_docs):
            for rank, doc in enumerate(docs):
                key = self._key(doc)
                store.setdefault(key, doc)
                scores[key] = scores.get(key, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked_keys = sorted(scores, key=lambda k_: scores[k_], reverse=True)
        return [store[key] for key in ranked_keys[: self.k]]

    def get_relevant_documents(self, query: str) -> list[Document]:
        """兼容 LangChain Retriever 的旧接口。"""
        return self.invoke(query)
