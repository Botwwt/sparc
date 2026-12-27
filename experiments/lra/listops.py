"""Seeded ListOps expressions in canonical parenthesized sort order."""

import random

import numpy as np

from .data import SPLITS, TASKS

# Single characters encode the four operators, retaining the lexical order of
# [MAX, [MED, [MIN, [SM. Digits sort before them and X denotes a closing ].
_IDS = bytes.maketrans(b"0123456789XABCD", bytes(range(1, 16)))


def expression(rng, depth=1):
    if depth >= 10 or rng.random() > 0.25:
        value = rng.randrange(10)
        return bytes([48 + value]), value, 1

    children = [expression(rng, depth + 1) for _ in range(rng.randint(2, 10))]
    operator = rng.choice(b"CABD")  # MIN, MAX, MED, SUM modulo 10
    values = [value for _, value, _ in children]
    if operator == ord("A"):
        label = max(values)
    elif operator == ord("B"):
        values.sort()
        i = len(values) // 2
        label = (values[i] + values[(len(values) - 1) // 2]) // 2
    elif operator == ord("C"):
        label = min(values)
    else:
        label = sum(values) % 10

    # Left-associated application, followed by the end token. Repeated '(' is
    # significant for sorting even though parentheses are removed for training.
    prefix = b"(" * (len(children) + 1) + bytes([operator])
    source = prefix + b"".join(child + b")" for child, _, _ in children) + b"X)"
    return source, label, 2 + sum(length for _, _, length in children)


def encode(source):
    return source.translate(_IDS, delete=b"()")


def listops():
    spec = TASKS["listops"]
    rng = random.Random(1729)
    unique = {}
    while len(unique) < sum(spec.counts):
        source, label, length = expression(rng)
        if 500 < length < spec.length and source not in unique:
            unique[source] = label
            if len(unique) % 5000 == 0:
                print(f"Generated {len(unique)} unique expressions", flush=True)
    keys = sorted(unique)
    rng.shuffle(keys)

    def records(keys):
        for key in keys:
            tokens = encode(key)
            values = np.zeros(spec.length, np.uint8)
            values[: len(tokens)] = np.frombuffer(tokens, np.uint8)
            yield values, len(tokens), unique[key]

    start = 0
    for split, count in zip(SPLITS, spec.counts):
        yield split, records(keys[start : start + count])
        start += count
