import csv
import gzip
import json
import random
from collections import Counter
from pathlib import Path


def ratings(raw):
    return json.loads(raw.replace("'", '"'))


def load(root, limit, seed):
    rng = random.Random(seed)
    users = []
    items = set()
    counts = Counter()
    eligible = 0
    with gzip.open(Path(root) / "user_ratings.gz", "rt") as f:
        csv.field_size_limit(100_000_000)
        for total, row in enumerate(csv.DictReader(f), 1):
            train = ratings(row["trainRatings"])
            counts.update(train.values())
            items.update(train)
            if len(train) < 6:
                continue
            eligible += 1
            entry = row["userId"], train, row["testRatings"]
            if eligible <= limit:
                users.append(entry)
            else:
                j = rng.randrange(eligible)
                if j < limit:
                    users[j] = entry
    return {u: (t, test) for u, t, test in users}, [
        total,
        len(items),
        counts[0],
        counts[1],
    ]


def split(users, seed):
    rng = random.Random(seed)
    parts = [{}, {}, {}]
    for u, (train, _) in users.items():
        keys = sorted(train)
        rng.shuffle(keys)
        n = len(keys) // 5
        for part, ids in zip(parts, [keys[: -2 * n], keys[-2 * n : -n], keys[-n:]]):
            part[u] = {i: train[i] for i in ids}
    return parts


def metadata(path, catalog):
    with gzip.open(path, "rt", newline="") as f:
        return {
            row["itemId"]: (row["title"], row["content"][:3000])
            for row in csv.DictReader(f)
            if row["itemId"] in catalog
        }


def targets_for(rows, seen, catalog):
    targets = {}
    positives = excluded = repeat = 0
    for u, t in rows.items():
        likes = {i for i, v in t.items() if v}
        positives += len(likes)
        excluded += len(likes - catalog)
        repeat += len(likes & catalog & seen[u].keys())
        valid = (likes & catalog) - seen[u].keys()
        if valid:
            targets[u] = valid
    return targets, {
        "users": len(targets),
        "excluded_users": len(rows) - len(targets),
        "positives": positives,
        "outside_catalog": excluded,
        "already_seen": repeat,
        "valid": sum(map(len, targets.values())),
    }
