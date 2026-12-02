"""Vote on a new item's tier using comparable historical attribute sets."""

import numpy as np
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer

from .data import TIERS, batch_num
from .decision import scores_from_proba
from .features import TIER_TO_Y, _tokens


def item_to_item(train, test):
    """Return tier votes and evidence strength for each test item."""
    votes = np.zeros((len(test), len(TIERS)))
    strength = np.zeros(len(test))
    train_text = train["attr_vals"].fillna("").values
    test_text = test["attr_vals"].fillna("").values
    train_batch = batch_num(train["listing_batch"]).values
    test_batch = batch_num(test["listing_batch"]).values
    train_has_terms = np.array([bool(_tokens(s)) for s in train_text], dtype=bool)
    test_has_terms = np.array([bool(_tokens(s)) for s in test_text], dtype=bool)
    tiers = train["tier"].map(TIER_TO_Y).values
    train_leaf, train_main = train["cate_code"].values, train["shop_main_cate"].values
    test_leaf, test_main = test["cate_code"].values, test["shop_main_cate"].values

    for batch in np.unique(test_batch[test_has_terms]):
        ref = (train_batch < batch) & train_has_terms
        rows = np.flatnonzero((test_batch == batch) & test_has_terms)
        if not ref.any():
            continue
        vec = TfidfVectorizer(tokenizer=_tokens, token_pattern=None, lowercase=False)
        index = vec.fit_transform(train_text[ref]).T.tocsr()
        leaf, main, y = train_leaf[ref], train_main[ref], tiers[ref].astype(int)

        # Compute sparse cosine blocks to bound memory even for widely shared terms.
        for start in range(0, len(rows), 128):
            block = rows[start:start + 128]
            matches = (vec.transform(test_text[block]) @ index).tocsr()
            for j, row in enumerate(block):
                begin, end = matches.indptr[j:j + 2]
                pos = matches.indices[begin:end]
                same_leaf = (test_leaf[row] != "") & (test_leaf[row] == leaf[pos])
                same_main = (test_main[row] != "") & (test_main[row] == main[pos])
                sim = matches.data[begin:end] * np.where(same_leaf, 1.0, 0.75)
                keep = (same_leaf | same_main) & (sim >= 0.30)
                if not keep.any():
                    continue
                counts = _tier_votes(sim[keep], y[pos[keep]])
                mass = counts.sum()
                votes[row] = counts / mass
                strength[row] = mass / (mass + 2.0)
    return votes, strength


def _tier_votes(similarity, tiers, k=32):
    weights = similarity ** 2
    if len(similarity) > k:
        cutoff = np.partition(similarity, -k)[-k]
        tied = similarity == cutoff
        weights[similarity < cutoff] = 0.0
        # Split the boundary slots across all equally similar items.
        weights[tied] *= (k - np.count_nonzero(similarity > cutoff)) / tied.sum()
    order = np.lexsort((similarity, tiers))
    return np.bincount(tiers[order], weights=weights[order], minlength=len(TIERS))


def blend_rank(scores, votes, strength, batches):
    """Map each batch's neighbor ranking to its covered items' score distribution."""
    covered = strength > 0
    scores = scores.copy()
    for batch in np.unique(batches[covered]):
        rows = covered & (batches == batch)
        current = scores[rows]
        ranks = rankdata(scores_from_proba(votes[rows]), method="average") - 1.0
        target = np.interp(ranks, np.arange(len(current)), np.sort(current))
        scores[rows] = current + strength[rows] * (target - current)
    return scores
