"""Build deterministic, synthetic cases from the local Qdrant catalog."""
import json
import os
import random
import re
from pathlib import Path
from urllib.request import Request, urlopen

COLLECTION = "Amazon-items-collection-01-hybrid-search"
DATA = Path(__file__).with_name("catalog_cases.jsonl")


def catalog():
    base = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    url = f"{base}/collections/{COLLECTION}/points/scroll"
    body = {"limit": 1001, "with_payload": ["parent_asin", "description", "price"]}
    req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as response:
        points = json.load(response)["result"]["points"]
    items = {p["payload"]["parent_asin"]: p["payload"] for p in points}
    if len(items) != 1000 or len(points) != 1000:
        raise ValueError("Expected 1,000 unique catalog products")
    return items


def words(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def build(items):
    rng = random.Random(42)
    titles = {k: words(v["description"]) for k, v in items.items()}
    corpus = "\n".join(titles.values())
    labels = {}
    for key in sorted(items):
        title = items[key]["description"].strip()
        tokens = list(re.finditer(r"\S+", title))
        if len(tokens) >= 10:
            label = title[:tokens[8].end()].rstrip(",;:-([/")
            if len(label) < 105 and corpus.count(words(label)) == 1:
                labels[key] = label
    keys = list(labels)
    rng.shuffle(keys)
    cases = []

    def add(kind, question, ids, **extra):
        cases.append({"inputs": {"question": question},
                      "outputs": {"reference_context_ids": ids, **extra},
                      "metadata": {"kind": kind, "source": COLLECTION}})

    for i in range(80):
        k = keys.pop()
        prefix = ["Can you find", "What are the features of",
                  "Do you carry", "Tell me about"][i % 4]
        add("single", f'{prefix} "{labels[k]}"?', [k])
    for _ in range(30):
        a = keys.pop()
        terms = set(words(labels[a]).split())
        b = max(keys, key=lambda k: len(terms & set(words(labels[k]).split())))
        keys.remove(b)
        add("comparison", f'Compare "{labels[a]}" with "{labels[b]}".', [a, b])
    for k in [k for k in keys if isinstance(items[k].get("price"), (int, float))
              and items[k]["price"] > 0][:25]:
        keys.remove(k)
        add("price", f'What is the listed price of "{labels[k]}"?', [k],
            price_usd=items[k]["price"])
    # Exhaustive lexical labels for deliberately underspecified queries.
    seen = set()
    for k in keys:
        term = " ".join(titles[k].split()[:2])
        if len(term) < 7 or term in seen:
            continue
        matches = sorted(i for i, t in titles.items() if f" {term} " in f" {t} ")
        if 2 <= len(matches) <= 5:
            add("ambiguous", f"Show me {term} options.", matches)
            seen.add(term)
        if len(seen) == 15:
            break
    for product in ["harpsichord", "bagpipes", "trombone", "bassoon", "ukulele",
                    "snowshoes", "kayak paddle", "saxophone", "pottery wheel",
                    "crochet hook", "chessboard", "archery bow", "horse saddle",
                    "garden rake", "sourdough starter", "canoe paddle", "yoga bolster",
                    "tennis racket", "pasta maker", "cast iron skillet", "violin bow",
                    "tuba mouthpiece", "flute stand", "ballet slippers", "rowing oar",
                    "knitting needles", "paddleboard", "climbing harness"]:
        if product not in corpus:
            add("negative", f"Do you sell {product}?", [])
        if len(cases) == 170:
            break
    assert len(seen) == 15 and len({c["inputs"]["question"] for c in cases}) == 170
    rng.shuffle(cases)
    return cases


if __name__ == "__main__":
    cases = build(catalog())
    DATA.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf8")
    print(len(cases), DATA)
