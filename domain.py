"""The part that is trained from scratch on your own library: it starts at zero parameters,
gradually grows its vocabulary and classifier capacity as PDFs are uploaded and evaluated,
recognises the domain of a new PDF from its content alone, and says "new domain" when nothing fits.
"""
import os
import warnings
from collections import Counter

import numpy as np
from joblib import Parallel, delayed
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

NEW = "new domain"
BASE_WORDS = dict(stop_words="english", sublinear_tf=True, token_pattern=r"(?u)\b[^\W_]{3,}\b")
WORDS = dict(**BASE_WORDS, ngram_range=(1, 2), max_features=60000)

# Capacity ladder: (min_papers, min_chunks, max_features, ngram_range, C, label)
CAPACITY_TIERS = [
    (0, 0, 0, (1, 1), 1.0, "Seed"),
    (1, 1, 2500, (1, 1), 4.0, "Sprout"),
    (5, 60, 8000, (1, 1), 8.0, "Apprentice"),
    (12, 180, 24000, (1, 2), 14.0, "Researcher"),
    (30, 450, 60000, (1, 2), 20.0, "Specialist"),
]


def _sample(chunks, most=60):       # a 900-page book must not drown a 6-page paper
    return chunks if len(chunks) <= most else [chunks[i] for i in np.linspace(0, len(chunks) - 1, most).astype(int)]


def _tier_for(n_papers, n_chunks):
    idx = 0
    for i, (mp, mc, *_rest) in enumerate(CAPACITY_TIERS):
        if n_papers >= mp and n_chunks >= mc:
            idx = i
    return idx


def _held_out(docs, i, max_features, ngram_range, c):
    """Hide paper i, learn from all the others, and say which domain it would get."""
    m = DomainModel()._fit(docs[:i] + docs[i + 1:], max_features=max_features, ngram_range=ngram_range, c=c)
    p, ratio, _ = m._score(docs[i][1])
    return i, m.clf.classes_[p.argmax()], ratio


class DomainModel:
    def __init__(self):
        self.clf = None
        self.vec = None
        self.centres = None
        self.threshold = 1.35
        self.report = {}
        self.tier = 0
        self.max_features = 0
        self.ngram_range = (1, 1)
        self.c = 1.0

    def _fit(self, docs, max_features=2500, ngram_range=(1, 1), c=4.0):
        """docs: [(domain, [chunk texts])]. Every paper weighs the same inside a domain, every domain the same overall."""
        per = Counter(d for d, _ in docs)
        X, y, w = [], [], []
        for d, chunks in docs:
            samp = _sample(chunks)
            X += samp
            y += [d] * len(samp)
            w += [1 / len(samp) / per[d]] * len(samp)
        y, w = np.array(y), np.array(w) * len(w) / sum(w)
        self.max_features, self.ngram_range, self.c = max_features, ngram_range, c
        self.vec = TfidfVectorizer(
            min_df=2 if len(X) > 20 else 1,
            max_features=max_features,
            ngram_range=ngram_range,
            **BASE_WORDS,
        )
        M = self.vec.fit_transform(X)
        with threadpool_limits(1):      # these matrices are small: sharing them between cores is six times slower
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)      # scikit-learn 1.10 renames C; older versions need it
                self.clf = LogisticRegression(C=c, max_iter=2000).fit(M, y, sample_weight=w)
        cen = np.vstack([np.asarray(M[y == cls].multiply(w[y == cls][:, None]).sum(0)) for cls in self.clf.classes_])
        self.centres = cen / (np.linalg.norm(cen, axis=1, keepdims=True) + 1e-9)
        return self

    def _fit_vocab_only(self, all_chunks, max_features, ngram_range):
        """When fewer than 2 labelled domains exist, still grow vocabulary prototypes from uploaded papers."""
        X = [c for chunks in all_chunks for c in _sample(chunks) if c.strip()]
        if not X:
            return
        self.max_features, self.ngram_range = max_features, ngram_range
        vec = TfidfVectorizer(
            min_df=2 if len(X) > 25 else 1,
            max_features=max_features,
            ngram_range=ngram_range,
            **BASE_WORDS,
        )
        try:
            vec.fit(X)
            self.vec = vec
        except ValueError:
            self.vec = None

    def _score(self, chunks):
        M = self.vec.transform(_sample(chunks))
        p = self.clf.predict_proba(M).mean(0)
        doc = np.asarray(M.mean(0)).ravel()
        doc /= np.linalg.norm(doc) + 1e-9
        sim = np.sort(self.centres @ doc)
        # How much closer the paper is to its best domain than to the runner-up. Near 1 = belongs nowhere.
        return p, float(sim[-1] / (sim[-2] + 1e-9)), doc

    def _evaluate_tier(self, docs, tier_idx):
        _, _, max_f, ngrams, c, _ = CAPACITY_TIERS[tier_idx]
        per = Counter(d for d, _ in docs)
        right, wrong, ratios = 0, [], []
        testable = [i for i, (d, _) in enumerate(docs) if per[d] > 1]
        folds = testable if len(testable) <= 80 else testable[::len(testable) // 80 + 1]
        jobs = min(8, max(1, (os.cpu_count() or 2) // 2)) if len(folds) >= 12 else 1
        for i, guess, ratio in Parallel(n_jobs=jobs)(delayed(_held_out)(docs, i, max_f, ngrams, c) for i in folds):
            if guess == docs[i][0]:
                right += 1
                ratios.append(ratio)
            else:
                wrong.append(dict(paper=i, true=docs[i][0], guess=str(guess)))
        n = right + len(wrong)
        return right, wrong, ratios, (right / n if n else None)

    def train(self, docs, unlabelled_chunks=None):
        """Learn from uploaded papers, evaluate held-out accuracy, and promote capacity only when evaluation supports it."""
        docs = [(d or "unnamed", c or [""]) for d, c in docs]
        per = Counter(d for d, _ in docs)
        total_papers = len(docs) + len(unlabelled_chunks or [])
        total_chunks = sum(len(c) for _, c in docs) + sum(len(c) for c in (unlabelled_chunks or []))
        target_tier = _tier_for(total_papers, total_chunks)

        self.clf, self.vec, self.centres = None, None, None
        self.threshold = 1.35
        self.tier = target_tier
        self.max_features, self.ngram_range, self.c = CAPACITY_TIERS[target_tier][2:5]
        self.report = dict(domains=dict(per), papers=len(docs), total_papers=total_papers, tier=target_tier)

        if len(per) < 2:
            if total_papers > 0:
                _, _, max_f, ngrams, c, _ = CAPACITY_TIERS[max(1, target_tier)]
                self.c = c
                self._fit_vocab_only([c for _, c in docs] + (unlabelled_chunks or []), max_f, ngrams)
            self.report.update(self.parameter_stats())
            return self.report

        chosen_tier = max(1, target_tier)
        right, wrong, ratios, acc = self._evaluate_tier(docs, chosen_tier)

        # Evaluation-gated promotion: if the expanded tier drops accuracy vs the previous tier, keep the simpler one.
        if chosen_tier > 1 and acc is not None:
            p_right, p_wrong, p_ratios, p_acc = self._evaluate_tier(docs, chosen_tier - 1)
            if p_acc is not None and acc < p_acc - 0.02:
                chosen_tier = chosen_tier - 1
                right, wrong, ratios, acc = p_right, p_wrong, p_ratios, p_acc

        self.tier = chosen_tier
        _, _, max_f, ngrams, c, _ = CAPACITY_TIERS[chosen_tier]
        if len(ratios) >= 8:        # what a genuine member looks like, learned from the held-out papers
            self.threshold = float(np.clip(np.percentile(ratios, 5), 1.1, 1.6))
        self._fit(docs, max_features=max_f, ngram_range=ngrams, c=c)
        n = right + len(wrong)
        self.report.update(tested=n, correct=right, accuracy=acc, mistakes=wrong, **self.parameter_stats())
        return self.report

    def parameter_stats(self):
        """Exact count of learned vocabulary terms and classifier parameters currently held by the local model."""
        vocab = len(self.vec.vocabulary_) if self.vec is not None and hasattr(self.vec, "vocabulary_") else 0
        weights = 0
        if self.clf is not None:
            weights += int(self.clf.coef_.size + self.clf.intercept_.size)
        if self.centres is not None:
            weights += int(self.centres.size)
        return dict(
            tier=self.tier,
            tier_name=CAPACITY_TIERS[self.tier][5],
            vocab_size=vocab,
            weight_params=weights,
            total_params=vocab + weights,
            max_features=self.max_features,
            ngram_range=list(self.ngram_range),
            c=self.c,
        )

    def recognise(self, chunks):
        if self.clf is None or not chunks:
            return dict(domain=NEW, best=None, confidence=0.0, scores={}, evidence=[])
        p, ratio, doc = self._score(chunks)
        k = int(p.argmax())
        best = str(self.clf.classes_[k])
        coef = self.clf.coef_[k] if len(self.clf.coef_) > 1 else self.clf.coef_[0] * (1 if k else -1)
        push = doc * coef
        names = self.vec.get_feature_names_out()
        return dict(domain=best if ratio >= self.threshold else NEW, best=best, confidence=float(p[k]),
                    scores={str(c): round(float(x), 3) for c, x in sorted(zip(self.clf.classes_, p), key=lambda t: -t[1])},
                    evidence=[str(names[i]) for i in push.argsort()[::-1][:10] if push[i] > 0])

    def key_terms(self, n=15):
        """The vocabulary the model has learned to associate with each domain."""
        if self.clf is None:
            return {}
        names = self.vec.get_feature_names_out()
        rest = (self.centres.sum(0) - self.centres) / max(1, len(self.centres) - 1)
        return {str(c): [str(names[i]) for i in (self.centres[k] - rest[k]).argsort()[::-1][:n]] for k, c in enumerate(self.clf.classes_)}


def discover(docs):
    """No labels at all: group papers by content and name each group by its most distinctive terms."""
    texts = [" ".join(_sample(c, 40)) for c in docs]
    if len(texts) < 4:
        return [0] * len(texts), {0: _names(texts, [0] * len(texts))[0]} if texts else {}
    X = TfidfVectorizer(min_df=2, max_df=.6, **WORDS).fit_transform(texts).toarray()
    best = (-1, [0] * len(texts))
    for k in range(2, min(len(texts) // 2, 12) + 1):
        g = AgglomerativeClustering(k, metric="cosine", linkage="average").fit_predict(X)
        s = silhouette_score(X, g, metric="cosine")
        if s > best[0]:
            best = (s, g.tolist())
    return best[1], _names(texts, best[1])


def _names(texts, groups):
    v = TfidfVectorizer(max_df=1.0 if len(set(groups)) < 3 else .7, **WORDS)
    M = v.fit_transform(texts)
    words, g, out = v.get_feature_names_out(), np.array(groups), {}
    for k in sorted(set(groups)):
        mine = np.asarray(M[g == k].mean(0)).ravel()
        # a term counts only if most papers in the group use it
        mine *= np.asarray((M[g == k] > 0).mean(0)).ravel()
        other = np.asarray(M[g != k].mean(0)).ravel() if (g != k).any() else 0
        picked = []
        for i in (mine - other).argsort()[::-1]:
            if not any(set(words[i].split()) & set(p.split()) for p in picked):
                picked.append(words[i])
            if len(picked) == 3:
                break
        out[k] = " / ".join(picked)
    return out
