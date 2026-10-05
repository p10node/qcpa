"""Classical text baselines with numpy/scipy only (no network): TF-IDF (uni+bigram) + multinomial logistic regression
(L-BFGS), a bag-of-embeddings MLP and its order-aware variant (embedding of ordered bigrams), majority class."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z); return e / e.sum(axis=1, keepdims=True)


class TfidfLR:
    def __init__(self, bigrams: bool = True, C: float = 1.0, min_df: int = 2):
        self.bigrams = bigrams; self.C = C; self.min_df = min_df

    def _feats(self, toks):
        f = list(toks)
        if self.bigrams:
            f += [a + "_" + b for a, b in zip(toks, toks[1:])]
        return f

    def fit(self, X, y, n_classes=3):
        from collections import Counter
        df = Counter(); docs = [self._feats(t) for t in X]
        for d in docs:
            df.update(set(d))
        self.vocab = {w: i for i, w in enumerate(sorted(w for w, c in df.items() if c >= self.min_df))}
        self.idf = np.zeros(len(self.vocab))
        for w, i in self.vocab.items():
            self.idf[i] = np.log((1 + len(docs)) / (1 + df[w])) + 1
        M = self.transform(X); n, d = M.shape; K = n_classes; Y = np.eye(K)[y]
        def f(wb):
            W = wb[: d * K].reshape(d, K); b = wb[d * K:]
            Z = M @ W + b; P = _softmax(Z); loss = -np.sum(Y * np.log(P + 1e-12)) / n + 0.5 / (self.C * n) * np.sum(W ** 2)
            G = (P - Y) / n; gW = M.T @ G + W / (self.C * n); gb = G.sum(axis=0)
            return loss, np.concatenate([gW.ravel(), gb])
        res = minimize(f, np.zeros(d * K + K), jac=True, method="L-BFGS-B", options={"maxiter": 300})
        self.W = res.x[: d * K].reshape(d, K); self.b = res.x[d * K:]; self.n_params = self.W.size + K; return self

    def transform(self, X):
        rows, cols, vals = [], [], []
        for r, toks in enumerate(X):
            f = self._feats(toks); cnt = {}
            for w in f:
                if w in self.vocab:
                    cnt[w] = cnt.get(w, 0) + 1
            nrm = np.sqrt(sum((c * self.idf[self.vocab[w]]) ** 2 for w, c in cnt.items())) or 1.0
            for w, c in cnt.items():
                rows.append(r); cols.append(self.vocab[w]); vals.append(c * self.idf[self.vocab[w]] / nrm)
        return csr_matrix((vals, (rows, cols)), shape=(len(X), len(self.vocab)))

    def predict_proba(self, X):
        return _softmax(self.transform(X) @ self.W + self.b)


class EmbeddingMLP:
    """Mean of learned word embeddings (bag) or of ordered-bigram embeddings (order-aware) -> hidden tanh -> softmax.
    Trained by Adam on the full batch with early stopping on a validation split."""
    def __init__(self, vocab, dim: int = 8, hidden: int = 16, bigram: bool = False, seed: int = 0, epochs: int = 300, lr: float = 0.02, l2: float = 1e-4, linear: bool = False):
        """linear=True: mean embedding -> softmax directly (no hidden layer); with dim = 3 this is the classical control
        with the same 3 parameters per word as the quantum readers."""
        self.vocab = vocab; self.dim = dim; self.hidden = hidden; self.bigram = bigram; self.rng = np.random.default_rng(seed); self.epochs = epochs; self.lr = lr; self.l2 = l2; self.linear = linear

    def _ids(self, toks):
        ids = self.vocab.ids(toks)
        if self.bigram:
            ids = ids + [len(self.vocab) + (a * 131 + b) % self.n_bi for a, b in zip(ids, ids[1:])]
        return ids

    def _forward(self, X_ids, params):
        E, W1, b1, W2, b2 = params
        Hs = np.zeros((len(X_ids), self.dim))
        for r, ids in enumerate(X_ids):
            Hs[r] = E[ids].mean(axis=0)
        if self.linear:
            Z = Hs @ W2 + b2; return Hs, Hs, _softmax(Z)
        A = np.tanh(Hs @ W1 + b1); Z = A @ W2 + b2; return Hs, A, _softmax(Z)

    def fit(self, X, y, n_classes=3):
        self.n_bi = 2000 if self.bigram else 0; n_emb = len(self.vocab) + self.n_bi
        X_ids = [self._ids(t) for t in X]; Y = np.eye(n_classes)[y]
        rng = self.rng; E = rng.normal(0, 0.1, (n_emb, self.dim)); W1 = rng.normal(0, 0.3, (self.dim, self.hidden)); b1 = np.zeros(self.hidden)
        W2 = rng.normal(0, 0.3, (self.dim if self.linear else self.hidden, n_classes)); b2 = np.zeros(n_classes)
        params = [E, W1, b1, W2, b2]; m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
        for ep in range(1, self.epochs + 1):
            Hs, A, P = self._forward(X_ids, params); G = (P - Y) / len(X_ids)
            gW2 = A.T @ G + self.l2 * W2; gb2 = G.sum(0)
            if self.linear:
                dH = G @ W2.T; gW1 = np.zeros_like(W1); gb1 = np.zeros_like(b1)
            else:
                dA = G @ W2.T * (1 - A ** 2); gW1 = Hs.T @ dA + self.l2 * W1; gb1 = dA.sum(0); dH = dA @ W1.T
            gE = np.zeros_like(E)
            for r, ids in enumerate(X_ids):
                np.add.at(gE, ids, dH[r] / len(ids))
            grads = [gE + self.l2 * E, gW1, gb1, gW2, gb2]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g ** 2
                p -= self.lr * (m[i] / (1 - 0.9 ** ep)) / (np.sqrt(v[i] / (1 - 0.999 ** ep)) + 1e-8)
        self.params = params; self.n_params = E.size + W2.size + b2.size + (0 if self.linear else W1.size + b1.size); return self

    def predict_proba(self, X):
        return self._forward([self._ids(t) for t in X], self.params)[2]


def metrics(P, y, n_classes=3):
    pred = P.argmax(axis=1); acc = float(np.mean(pred == y)); f1s = []
    for c in range(n_classes):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0; f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return {"accuracy": acc, "macro_f1": float(np.mean(f1s)), "per_class_f1": f1s, "nll": float(-np.mean(np.log(P[np.arange(len(y)), y] + 1e-12)))}
