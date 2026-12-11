import math
import re

from .preprocessing import weighted_jaccard

BRAND_KEYS = ["Brand", "Brand Name", "Brand Name:"]
UNIT = r'\d+(?:inch|hz|p|i|k|w|ms|cm|mm|hdmi|usb|th|nd|rd|st|d)'
NUMBER = r'(\d+)(?:-(\d+)/(\d+)|(\.\d+))?'
SIZE_WORDS = ["weight", "height", "width", "depth", "dimension"]


def brand_from_features(features):
    """First word of the brand value in featuresMap, or None."""
    for key in BRAND_KEYS:
        if key in features:
            words = features[key].lower().split()
            return words[0]
    return None


def extract_brands(titles, all_features):
    """Brand per product: from featuresMap, otherwise the first title word that is a brand seen in featuresMap."""
    from_features = [brand_from_features(f) for f in all_features]
    known = {b for b in from_features if b is not None}

    brands = []
    for title, brand in zip(titles, from_features):
        if brand is None:
            for word in title.split():
                if word in known:
                    brand = word
                    break
        brands.append(brand)
    return brands


def model_codes(title):
    """Words with letters and digits that are not a unit, e.g. 'un46es6500'."""
    codes = set()
    for word in re.findall(r'[a-z0-9]+', title):
        has_letter = re.search(r'[a-z]', word)
        has_digit = re.search(r'\d', word)
        if has_letter and has_digit and not re.fullmatch(UNIT, word):
            codes.add(word)
    return codes


def to_number(whole, numerator, denominator, decimals):
    """The parts found by NUMBER as one number: '21-5/8' -> 21.625, '35.04' -> 35.04."""
    x = float(whole)
    if numerator and int(denominator) > 0:
        x += int(numerator) / int(denominator)
    if decimals:
        x += float(decimals)
    return x


def spec_numbers(features):
    """All numbers in the featuresMap values, rounded to whole numbers: '21-5/8"' -> '22', '35.04"' -> '35'."""
    numbers = set()
    for value in features.values():
        for parts in re.findall(NUMBER, value):
            numbers.add(str(round(to_number(*parts))))
    return numbers


def measurements(features):
    """Weights and sizes of the TV from the featuresMap (used as extra tokens in the LSH input), e.g. [34.6, 30.0, 25.0, 23.625, 39.0, 3.75, 9.875].
    Shipping and box sizes are skipped."""
    values = []
    for key, value in features.items():
        key = key.lower()
        if "shipping" in key or "box" in key:
            continue
        if not any(word in key for word in SIZE_WORDS):
            continue
        for parts in re.findall(NUMBER, value):
            values.append(to_number(*parts))
    return values


def measure_tokens(values):
    """Measurements as tokens for the LSH input, each one rounded and cut off at one decimal:
    39.875 -> 'm39.9' and 'm39.8', so that it shares a token with the 39.8 of another shop."""
    tokens = set()
    for x in values:
        rounded = round(x, 1)
        cut_off = math.floor(round(x * 10, 6)) / 10
        tokens.add(f"m{rounded:.1f}")
        tokens.add(f"m{cut_off:.1f}")
    return tokens


def compare_codes(a, b):
    """+1 if the products share a code, -1 if they do not, 0 if either is unknown."""
    if not a or not b:
        return 0
    if a & b:
        return 1
    return -1


def product_info(titles, all_features):
    """Brand, model codes, featuresMap numbers and measurements for every product."""
    return {
        "brand": extract_brands(titles, all_features),
        "codes": [model_codes(t) for t in titles],
        "numbers": [spec_numbers(f) for f in all_features],
        "measurements": [measurements(f) for f in all_features],
    }


def pair_features(i, j, sets, weights, number_weights, info):
    return [
        weighted_jaccard(sets[i], sets[j], weights),
        compare_codes(info["codes"][i], info["codes"][j]),
        weighted_jaccard(info["numbers"][i], info["numbers"][j], number_weights),
    ]
