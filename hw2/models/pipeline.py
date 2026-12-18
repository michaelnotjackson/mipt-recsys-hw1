from collections import Counter, defaultdict
from itertools import chain, islice
from math import log2
from pathlib import Path

import numpy as np

from .data import metadata, ratings, split, targets_for
from .pairs import build, fit, relevance


def lists_for(pairs, mask):
    out = defaultdict(list)
    for j, (a, b) in enumerate(pairs):
        if mask[j]:
            out[a].append((b, j))
    return out


def candidates(seen, lists):
    result = defaultdict(list)
    for a, v in seen.items():
        if v:
            for b, j in lists.get(a, ()):
                if b not in seen:
                    result[b].append(j)
    return result


def order(pool, scores):
    return sorted(pool, key=lambda b: -max(scores[j] for j in pool[b]))


def ndcg(top, target):
    dcg = sum(1 / log2(i + 2) for i, b in enumerate(top[:10]) if b in target)
    ideal = sum(1 / log2(i + 2) for i in range(min(10, len(target))))
    return dcg / ideal


def recall(top, target):
    return len(target.intersection(top)) / len(target)


class Experiment:
    def __init__(self, users, root, seed, catalog_size, k, epochs):
        self.users = users
        self.seed = seed
        self.h, self.train, self.val = split(users, seed)
        pop = Counter(i for t in self.h.values() for i, v in t.items() if v)
        self.ids = [i for i, _ in pop.most_common(catalog_size)]
        self.catalog = set(self.ids)
        meta = metadata(Path(root) / "item_meta.gz", self.catalog)
        pairs, x, self.weak = build(self.h, self.ids, meta, seed, k, epochs)
        self.rel, self.held, self.cut, self.label = relevance(pairs, x, self.weak, seed)
        self.x = np.column_stack([x, self.rel])
        self.raw = lists_for(pairs, np.ones(len(x), bool))
        self.keep = lists_for(pairs, self.rel >= self.cut)
        self.targets, self.protocol = targets_for(self.val, self.h, self.catalog)

    def filter_report(self, m):
        report = {}
        for name, lists, mask in [
            ("До фильтра", self.raw, self.held),
            ("После фильтра", self.keep, self.held & (self.rel >= self.cut)),
        ]:
            recalls = []
            for u, target in self.targets.items():
                top = order(candidates(self.h[u], lists), self.rel)[:m]
                recalls.append(recall(top, target))
            report[name] = {
                "Доля связанных": np.mean(self.weak[mask] >= self.label),
                "Средняя длина": sum(map(len, lists.values())) / len(self.ids),
                f"Recall@{m}": np.mean(recalls),
            }
        return report

    def groups(self, rows):
        for u, t in rows.items():
            for a, v in self.h[u].items():
                if v:
                    group = {b: j for b, j in self.keep.get(a, ()) if b in t}
                    if group:
                        yield u, group

    def features(self, pool):
        sizes = np.array(list(map(len, pool.values())))
        starts = sizes.cumsum() - sizes
        values = self.x[list(chain.from_iterable(pool.values()))]
        maxima = np.maximum.reduceat(values, starts, axis=0)
        means = np.add.reduceat(values, starts, axis=0) / sizes[:, None]
        return np.column_stack([sizes, maxima, means])

    def train_models(self):
        keys = list(self.h)
        np.random.default_rng(self.seed).shuffle(keys)
        first = set(keys[: len(keys) // 2])
        rows = [
            (self.x[j], self.train[u][b])
            for u, g in self.groups(self.train)
            if u in first
            for b, j in g.items()
        ]
        self.attr = fit(*zip(*rows), self.seed).predict(self.x)
        self.x = np.column_stack([self.x, self.attr])
        other = []
        for u, t in self.train.items():
            if u in first:
                continue
            pool = candidates(self.h[u], self.keep)
            rated = {b: pool[b] for b in t if b in pool}
            if rated:
                other.extend(zip(self.features(rated), [t[b] for b in rated]))
        self.ranker = fit(*zip(*other), self.seed)

    def group_report(self):
        scores = []
        for u, group in self.groups(self.val):
            target = {b for b in group if self.val[u][b]}
            if target and len(target) < len(group):
                scores.append(
                    [
                        ndcg(sorted(group, key=lambda b: -s[group[b]]), target)
                        for s in (self.rel, self.attr)
                    ]
                )
        return np.mean(scores, axis=0)

    def final(self):
        seen = {u: t for u, (t, _) in self.users.items()}
        targets, counts = targets_for(
            {u: ratings(raw) for u, (_, raw) in self.users.items()},
            seen,
            self.catalog,
        )
        scores = defaultdict(list)
        for u, target in targets.items():
            pool = candidates(seen[u], self.keep)
            ranked = []
            if pool:
                pred = self.ranker.predict(self.features(pool))
                ranked = [b for _, b in sorted(zip(pred, pool), reverse=True)[:10]]
            popular = (i for i in self.ids if i not in seen[u])
            for name, top in [
                ("Популярность", list(islice(popular, 10))),
                ("Релевантность", order(pool, self.rel)[:10]),
                ("Аттрактивность", order(pool, self.attr)[:10]),
                ("Финальный бустинг", ranked),
            ]:
                scores[name].append((ndcg(top, target), recall(top, target)))
        return counts, {name: np.mean(rows, axis=0) for name, rows in scores.items()}
