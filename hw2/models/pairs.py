import numpy as np
import torch
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def lightgcn(x, seed, epochs):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n, m = x.shape
    adj = sparse.bmat([[None, x], [x.T, None]], format="csr")
    d = sparse.diags(1 / np.sqrt(np.maximum(1, adj.sum(1).A1)))
    a = (d @ adj @ d).tocoo()
    graph = torch.sparse_coo_tensor(
        np.stack([a.row, a.col]), a.data.astype("f"), a.shape, check_invariants=True
    ).coalesce()
    e = torch.nn.Parameter(torch.randn(n + m, 32) * 0.1)
    opt = torch.optim.Adam([e], lr=0.04)

    def propagate():
        h = torch.sparse.mm(graph, e)
        return (e + h + torch.sparse.mm(graph, h)) / 3

    u, i = x.nonzero()
    keep = np.diff(x.indptr)[u] < m
    u, i = u[keep], i[keep]
    for _ in range(epochs):
        j = rng.integers(m, size=len(i))
        bad = x[u, j].A1 > 0
        while bad.any():
            j[bad] = rng.integers(m, size=bad.sum())
            bad = x[u, j].A1 > 0
        z = propagate()
        margin = (z[u] * (z[n + i] - z[n + j])).sum(1)
        loss = torch.nn.functional.softplus(-margin).mean() + 0.001 * e.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return normalize(propagate()[n:].detach().numpy())


def build(history, ids, meta, seed, k, epochs):
    idx = {i: j for j, i in enumerate(ids)}
    edges = [
        (r, idx[i])
        for r, t in enumerate(history.values())
        for i, v in t.items()
        if v and i in idx
    ]
    x = sparse.csr_matrix(
        (np.ones(len(edges)), tuple(zip(*edges))), shape=(len(history), len(ids))
    )
    cf = normalize(x.T)
    graph = lightgcn(x, seed, epochs)
    title, body = zip(*(meta[i] for i in ids))
    text = TfidfVectorizer(max_features=30000, dtype=np.float32).fit_transform(
        [a + " " + b for a, b in zip(title, body)]
    )
    latent = normalize(TruncatedSVD(64, random_state=seed).fit_transform(text))
    words = [set(t.lower().split()) for t in title]
    pop = np.log1p(x.sum(0).A1)
    pairs = []
    features = []
    labels = []
    for start in range(0, len(ids), 128):
        block = slice(start, start + 128)
        co = (cf[block] @ cf.T).toarray()
        g = graph[block] @ graph.T
        lex = (text[block] @ text.T).toarray()
        emb = latent[block] @ latent.T
        for r, scores in enumerate(co + g + lex + emb):
            a = start + r
            scores[a] = -np.inf
            for b in np.argsort(-scores, kind="stable")[:k]:
                pairs.append((ids[a], ids[b]))
                features.append(
                    [
                        co[r, b],
                        g[r, b],
                        pop[a],
                        pop[b],
                        len(words[a] & words[b]) / max(1, len(words[a] | words[b])),
                    ]
                )
                labels.append((lex[r, b] + emb[r, b]) / 2)
    return pairs, np.asarray(features), np.asarray(labels)


def fit(x, y, seed):
    return HistGradientBoostingRegressor(
        max_iter=60,
        max_leaf_nodes=15,
        min_samples_leaf=5,
        early_stopping=False,
        random_state=seed,
    ).fit(x, y)


def relevance(pairs, x, y, seed):
    keys = list(dict.fromkeys(tuple(sorted(p)) for p in pairs))
    np.random.default_rng(seed).shuffle(keys)
    held = set(keys[: len(keys) // 5])
    mask = np.array([tuple(sorted(p)) in held for p in pairs])
    model = fit(x[~mask], y[~mask], seed)
    scores = model.predict(x)
    return scores, mask, np.quantile(scores[~mask], 0.35), np.quantile(y[~mask], 0.65)
