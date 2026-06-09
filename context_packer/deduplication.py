"""
Deduplication: remove near-duplicate chunks via cosine similarity or MinHash.
"""
from typing import List, Literal

Method = Literal["cosine", "minhash"]


def deduplicate(
    chunks: List[str],
    method: Method = "cosine",
    threshold: float = 0.85,
) -> List[str]:
    """
    Return a deduplicated list of chunks.

    Parameters
    ----------
    chunks    : list of text strings
    method    : 'cosine' (TF-IDF vectors) or 'minhash' (LSH, needs datasketch)
    threshold : similarity above which a chunk is considered a duplicate (0–1)
    """
    if method == "cosine":
        return _cosine_dedup(chunks, threshold)
    elif method == "minhash":
        return _minhash_dedup(chunks, threshold)
    else:
        raise ValueError(f"Unknown deduplication method: {method!r}")


def _cosine_dedup(chunks: List[str], threshold: float) -> List[str]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError:
        raise ImportError(
            "scikit-learn not installed. Run: pip install context-packer[cosine]"
        )

    if len(chunks) <= 1:
        return chunks

    vectorizer = TfidfVectorizer()
    tfidf = vectorizer.fit_transform(chunks)
    sim_matrix = cosine_similarity(tfidf)

    keep = [True] * len(chunks)
    for i in range(len(chunks)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(chunks)):
            if keep[j] and sim_matrix[i, j] >= threshold:
                keep[j] = False

    return [c for c, k in zip(chunks, keep) if k]


def _minhash_dedup(chunks: List[str], threshold: float) -> List[str]:
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError:
        raise ImportError(
            "datasketch not installed. Run: pip install context-packer[minhash]"
        )

    lsh = MinHashLSH(threshold=threshold, num_perm=128)
    minhashes = []

    for i, chunk in enumerate(chunks):
        m = MinHash(num_perm=128)
        for word in chunk.lower().split():
            m.update(word.encode("utf-8"))
        minhashes.append(m)
        lsh.insert(str(i), m)

    seen, keep = set(), []
    for i, chunk in enumerate(chunks):
        if i in seen:
            continue
        result = lsh.query(minhashes[i])
        dupes = {int(r) for r in result if int(r) != i}
        seen.update(dupes)
        keep.append(chunk)

    return keep
