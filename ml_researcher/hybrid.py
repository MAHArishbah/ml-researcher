"""BM 25 keyword index + RRF"""
import re

from .bm25 import Bm25Arrays

_TOKEN=re.compile(r"[a-z0-9]+") # "Fokker-Planck" -> ["fokker", "planck"]

def tokenize(text:str)->list:
    return _TOKEN.findall(text.lower())

class KeywordIndex:
    def __init__(self, ids, docs):
        self.ids = ids
        self.bm25 = Bm25Arrays.build(map(tokenize, docs)) if docs else None

    @classmethod
    def of(cls, ids, arrays: Bm25Arrays):
        """An index whose arrays were built or loaded elsewhere (store_chroma keeps them on disk)."""
        kw = cls(ids, None)
        kw.bm25 = arrays
        return kw

    def top(self, query: str, n: int) -> list:
        """IDs of the n best keyword matches (only chunks sharing at least one term)."""
        if self.bm25 is None:
            return []
        q_toks = tokenize(query)
        if not q_toks:
            return []
        scores = self.bm25.get_scores(q_toks)
        order = scores.argsort()[::-1][:n]
        hits = [self.ids[i] for i in order if scores[i] > 0]
        if hits:
            return hits
        # BM25Okapi IDF is log((N - df + 0.5)/(df + 0.5)) <= 0 when N <= 2*df (e.g. a 2-chunk doc); fall back to overlap
        q_set = set(q_toks)
        overlaps = [(int(c), -i, self.ids[i]) for i, c in enumerate(self.bm25.overlaps(q_set))]
        overlaps.sort(reverse=True)
        return [doc_id for count, _, doc_id in overlaps[:n] if count > 0]

def rrf(rankings,k:int=60)->list:
    """Fuse ranked ID lists by rank: score(d) = sum over lists of 1/(k + rank)."""
    fused={}
    for ranking in rankings:
        for rank,doc_id in enumerate(ranking,start=1):
            fused[doc_id]=fused.get(doc_id,0.0) + 1/(k+rank)
    return sorted(fused,key=fused.get,reverse=True)
