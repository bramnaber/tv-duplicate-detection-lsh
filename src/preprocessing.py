import json
import math
import re

import pandas as pd

from .evaluation import divide

SHOP_NAMES = ["newegg.com", "best buy", "thenerds.net"]


def clean_title(title):
    t = title.lower()
    t = re.sub(r'(\d+(?:\.\d+)?)\s*-?\s*(?:"|”|\'\'|inches|inch)', r'\1inch', t)
    t = re.sub(r'(\d+)\s*-?\s*hz\b', r'\1hz', t)
    for shop in SHOP_NAMES:
        t = t.replace(shop, " ")
    t = re.sub(r'(?<=\w)-(?=\w)', '', t)
    t = re.sub(r'[/()\[\]:,;!?*]', ' ', t)
    t = re.sub(r'\s+', ' ', t).strip(" -")
    return t


def load_products(path="data/TVs-all-merged.json"):
    """Load the JSON file into a DataFrame with one row per product, including the cleaned title."""
    with open(path) as f:
        data = json.load(f)

    rows = []
    for model_id, products in data.items():
        for product in products:
            rows.append({
                "model_id": model_id,
                "shop": product["shop"],
                "title": product["title"],
                "features": product["featuresMap"],
            })
    df = pd.DataFrame(rows)
    df["clean_title"] = [clean_title(t) for t in df["title"]]
    return df


def word_tokens(text):
    """The set of words of text: 'samsung 46inch led' -> {'samsung', '46inch', 'led'}."""
    return set(text.split())


def model_words(tokens):
    """The tokens with both a letter and a digit, as in MSMP: {'46inch', '120hz', 'un46es6500'}."""
    words = set()
    for token in tokens:
        if re.search(r'[a-z]', token) and re.search(r'\d', token):
            words.add(token)
    return words


def idf_weights(token_sets):
    """Weight per token: log(number of sets / number of sets containing the token)."""
    counts = {}
    for s in token_sets:
        for token in s:
            counts[token] = counts.get(token, 0) + 1

    n = len(token_sets)
    weights = {}
    for token, count in counts.items():
        weights[token] = math.log(n / count)
    return weights


def set_weight(s, weights):
    """Sum of the weights of the tokens in s."""
    total = 0
    for token in s:
        total += weights[token]
    return total


def weighted_jaccard(a, b, weights):
    """Weight of the shared tokens divided by the weight of all tokens of a and b."""
    shared = set_weight(a & b, weights)
    total = set_weight(a | b, weights)
    return divide(shared, total)
