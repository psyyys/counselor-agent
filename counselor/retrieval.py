"""混合检索（Hybrid RAG）：BM25（含临床同义词扩展）+ 可选向量语义检索（DenseIndex）+ RRF 融合。

默认零费用模式仅跑 BM25 + 临床同义词扩展；配置 embedding_model 并运行 build_index --with-vectors 后自动启用 Hybrid RRF。
"""
import math
import pickle
import re
from array import array
from collections import Counter, defaultdict
from pathlib import Path

_EN = re.compile(r"[a-z][a-z\-']+")
_ZH = re.compile(r"[一-鿿]+")
_EN_STOP = set("the a an and or of to in on for is are was were be been it this that with as at by from "
               "you your we our they their he she his her i me my not but if so do does did can will".split())

CLINICAL_SYNONYMS: dict[str, tuple[str, ...]] = {
    "睡不着": ("失眠", "睡眠"),
    "失眠": ("睡不着", "早醒"),
    "胸闷": ("惊恐", "焦虑"),
    "喘不过气": ("惊恐", "呼吸急促", "焦虑"),
    "废物": ("自我贬低", "无价值", "核心信念"),
    "没用": ("自我贬低", "无价值"),
    "不想出门": ("回避", "行为激活"),
    "躺平": ("回避", "动力不足", "行为激活"),
    "胡思乱想": ("反刍", "思虑", "自动思维"),
    "停不下来": ("反刍", "过度担忧"),
    "情绪失控": ("痛苦耐受", "情绪调节"),
    "崩溃": ("痛苦耐受", "情绪调节", "稳定化"),
    "讨好": ("人际效能", "界限"),
    "怕拒绝": ("人际效能", "界限"),
}


def expand_query(query: str) -> str:
    """轻量临床同义词扩展，提升纯 BM25 对口语隐喻表达的召回率。"""
    extras = []
    for k, vals in CLINICAL_SYNONYMS.items():
        if k in query:
            extras.extend(vals)
    return f"{query} {' '.join(dict.fromkeys(extras))}".strip() if extras else query


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = [w for w in _EN.findall(text) if w not in _EN_STOP]
    for run in _ZH.findall(text):
        if len(run) == 1:
            tokens.append(run)
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


class BM25Index:
    def __init__(self, docs: list[dict], texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = []
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            self.lengths.append(sum(tf.values()))
            for tok, n in tf.items():
                self.postings[tok].append((i, n))
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        n_docs = len(docs)
        self.idf = {t: math.log(1 + (n_docs - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.postings = dict(self.postings)

    def search(self, query: str, k: int = 5, where=None, expand: bool = True) -> list[tuple[float, dict]]:
        q = expand_query(query) if expand else query
        scores: dict[int, float] = defaultdict(float)
        for tok in set(tokenize(q)):
            idf = self.idf.get(tok)
            if idf is None:
                continue
            for i, tf in self.postings[tok]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda x: -x[1])
        out = []
        for i, s in ranked:
            if where is None or where(self.docs[i]):
                out.append((s, self.docs[i]))
                if len(out) >= k:
                    break
        return out

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "BM25Index":
        with open(path, "rb") as f:
            return pickle.load(f)


def _l2_normalize(vec: list[float]) -> array:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return array("f", (v / norm for v in vec))


class Embedder:
    """OpenAI 兼容 Embedding API 客户端（批量调用、L2 归一化）。"""

    def __init__(self, api_key: str, base_url: str, model: str, batch_size: int = 32):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=60)
        self.model = model
        self.batch_size = batch_size

    def embed(self, texts: list[str]) -> list[array]:
        out: list[array] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [t[:2000] for t in texts[i:i + self.batch_size]]
            resp = self.client.embeddings.create(model=self.model, input=batch)
            for item in sorted(resp.data, key=lambda d: d.index):
                out.append(_l2_normalize(item.embedding))
        return out

    def embed_one(self, text: str) -> array:
        return self.embed([text])[0]


class DenseIndex:
    """纯 Python 向量索引（array('f') 存储 + 余弦点积），零重依赖。"""

    def __init__(self, docs: list[dict], vectors: list):
        self.docs = docs
        self.vectors = [v if isinstance(v, array) else _l2_normalize(list(v)) for v in vectors]

    def search(self, query_vec, k: int = 5, where=None) -> list[tuple[float, dict]]:
        qv = query_vec if isinstance(query_vec, array) else _l2_normalize(list(query_vec))
        scores = []
        for i, dv in enumerate(self.vectors):
            if where is not None and not where(self.docs[i]):
                continue
            s = sum(a * b for a, b in zip(qv, dv))
            scores.append((s, i))
        scores.sort(key=lambda x: -x[0])
        return [(s, self.docs[i]) for s, i in scores[:k]]

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "DenseIndex":
        with open(path, "rb") as f:
            return pickle.load(f)


class LocalSVDIndex:
    """本地密集/稀疏语义向量索引（TF-IDF char_wb n-gram + L2 归一化余弦检索，零 API 费用、无需后台服务）。
    注：Windows Anaconda 上 TruncatedSVD 易触发 MKL/OpenBLAS 线程死锁，默认直接保留 L2 归一化 CSR 矩阵（构建 <3s、检索 <15ms）。"""

    def __init__(self, docs: list[dict], vectorizer, svd, matrix):
        self.docs = docs
        self.vectorizer = vectorizer
        self.svd = svd
        self.matrix = matrix

    @classmethod
    def build(cls, docs: list[dict], texts: list[str], n_components: int = 96,
              max_features: int = 20000, use_svd: bool = False) -> "LocalSVDIndex":
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=max_features,
                              sublinear_tf=True, norm="l2", dtype=np.float32)
        tfidf = vec.fit_transform(texts)
        if not use_svd:
            return cls(docs, vec, None, tfidf)
        from sklearn.decomposition import TruncatedSVD
        n_comp = min(n_components, max(2, min(tfidf.shape) - 1))
        svd = TruncatedSVD(n_components=n_comp, algorithm="arpack", random_state=42)
        mat = svd.fit_transform(tfidf).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat /= norms
        return cls(docs, vec, svd, mat)

    def search(self, query: str, k: int = 15, where=None) -> list[tuple[float, dict]]:
        import numpy as np
        q = expand_query(query)
        q_tfidf = self.vectorizer.transform([q])
        if self.svd is None:
            scores = np.asarray(self.matrix.dot(q_tfidf.T).toarray()).ravel()
        else:
            qv = self.svd.transform(q_tfidf).astype(np.float32)[0]
            norm = float(np.linalg.norm(qv)) or 1.0
            qv /= norm
            scores = self.matrix @ qv
        pool_n = len(scores) if where is not None else min(len(scores), max(k * 2, 30))
        if pool_n >= len(scores):
            order = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, pool_n)[:pool_n]
            order = idx[np.argsort(-scores[idx])]
        out = []
        for i in order:
            sc = float(scores[int(i)])
            if sc <= 0:
                break
            d = self.docs[int(i)]
            if where is None or where(d):
                out.append((sc, d))
                if len(out) >= k:
                    break
        return out

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "LocalSVDIndex":
        with open(path, "rb") as f:
            return pickle.load(f)


RERANK_SYSTEM = """你是心理咨询检索精排器（Reranker）。根据【查询内容】，从下列候选中选出最贴切、最有临床参考价值的条目。
只输出 JSON：{{"ranked": [序号1, 序号2, ...]}}（序号从 1 开始，按相关性从高到低排列，最多返回 {k} 个）。"""


class LLMReranker:
    """Listwise 轻量模型重排器（如 qwen3.8-flash, thinking=False）；任何异常自动回退原顺序。"""

    def __init__(self, llm, model: str, use_critic_client: bool = True, max_candidates: int = 10):
        self.llm = llm
        self.model = model
        self.use_critic_client = use_critic_client
        self.max_candidates = max_candidates

    def rerank(self, query: str, candidates: list[dict], k: int = 3, text_fn=None) -> list[dict]:
        if len(candidates) <= k or self.llm is None or not self.model:
            return candidates[:k]
        pool = candidates[:self.max_candidates]
        fmt = text_fn or (lambda d: f"{d.get('name', '')} {d.get('client', '')} {d.get('description', d.get('reply', ''))}")
        lines = [f"{i}. {str(fmt(d)).replace(chr(10), ' ')[:180]}" for i, d in enumerate(pool, 1)]
        try:
            from .llm import parse_json
            raw = self.llm.chat(
                self.model,
                [
                    {"role": "system", "content": RERANK_SYSTEM.format(k=k)},
                    {"role": "user", "content": f"【查询内容】\n{query[:400]}\n\n【候选】\n" + "\n".join(lines)},
                ],
                temperature=0.0,
                json_mode=True,
                thinking=False,
                use_critic_client=self.use_critic_client,
            )
            data = parse_json(raw)
            ranked = data.get("ranked") or []
            seen, out = set(), []
            for idx in ranked:
                try:
                    j = int(idx) - 1
                except (TypeError, ValueError):
                    continue
                if 0 <= j < len(pool) and j not in seen:
                    seen.add(j)
                    out.append(pool[j])
                if len(out) >= k:
                    break
            if not out:
                return candidates[:k]
            for j, item in enumerate(pool):
                if len(out) >= k:
                    break
                if j not in seen:
                    out.append(item)
            return out
        except Exception:
            return candidates[:k]


class HybridIndex:
    """BM25 + Dense 向量（API DenseIndex 或本地 LocalSVDIndex）RRF 融合 + 可选 LLMReranker 精排。"""

    def __init__(self, bm25: BM25Index, dense: DenseIndex | None = None, embedder: Embedder | None = None,
                 local_svd: LocalSVDIndex | None = None, reranker: LLMReranker | None = None,
                 rrf_k: int = 60, w_bm25: float = 1.0, w_dense: float = 1.0, rerank_top_k: int = 10):
        self.bm25 = bm25
        self.dense = dense
        self.embedder = embedder
        self.local_svd = local_svd
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_dense = w_dense
        self.rerank_top_k = rerank_top_k

    @property
    def docs(self) -> list[dict]:
        return self.bm25.docs

    def search(self, query: str, k: int = 5, where=None,
               use_rerank: bool = False, rerank_text_fn=None) -> list[tuple[float, dict]]:
        pool_k = max(k * 3, 15)
        bm25_hits = self.bm25.search(query, k=pool_k, where=where)
        vec_hits = []
        if self.dense and self.embedder:
            try:
                qvec = self.embedder.embed_one(query)
                vec_hits = self.dense.search(qvec, k=pool_k, where=where)
            except Exception:
                vec_hits = []
        elif self.local_svd is not None:
            try:
                vec_hits = self.local_svd.search(query, k=pool_k, where=where)
            except Exception:
                vec_hits = []

        if not vec_hits:
            fused = bm25_hits
        else:
            rrf: dict[int, float] = defaultdict(float)
            by_id: dict[int, dict] = {}
            for rank, (_, d) in enumerate(bm25_hits, 1):
                did = id(d)
                by_id[did] = d
                rrf[did] += self.w_bm25 / (self.rrf_k + rank)
            for rank, (_, d) in enumerate(vec_hits, 1):
                did = id(d)
                by_id[did] = d
                rrf[did] += self.w_dense / (self.rrf_k + rank)
            ranked = sorted(rrf.items(), key=lambda x: -x[1])
            fused = [(s, by_id[did]) for did, s in ranked]

        if use_rerank and self.reranker is not None and len(fused) > k:
            top_docs = self.reranker.rerank(
                query, [d for _, d in fused[:self.rerank_top_k]], k=k, text_fn=rerank_text_fn
            )
            return [(1.0 / (rank + 1), d) for rank, d in enumerate(top_docs)]
        return fused[:k]
