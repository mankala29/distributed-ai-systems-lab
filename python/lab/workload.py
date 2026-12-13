"""Seeded synthetic travel workload and the POC 01 prefix cases (experiments A-E).

Lengths are in MOCK tokens (one whitespace-separated word = one token). Real runs
must re-tokenize with the model's tokenizer and chat template, then re-check them.
"""

import random
from typing import Dict, List

MOCK_TOKENIZER = "mock_whitespace_v1"
DESTINATIONS = ("japan", "italy", "portugal")
GUIDE_VERSION = "1"

COMMON = "You are a travel planning assistant. All places and prices here are fictional."
ROLES = {
    "itinerary": "Role: itinerary agent. Propose activities and a day by day schedule.",
    "budget": "Role: budget agent. Estimate transport and accommodation costs.",
}
_WORDS = (
    "harbor temple market museum garden rail ferry walking evening morning quiet "
    "crowded ticket station district coast hill old town food tour gallery park"
).split()


def tokenize(text: str) -> List[str]:
    return text.split()


def shared_prefix(destination: str, length: int, seed: int) -> List[str]:
    """Common instruction plus guide, exactly `length` mock tokens.

    A shorter guide is a prefix of a longer one with the same destination and seed.
    """
    head = tokenize("%s Guide: %s version %s." % (COMMON, destination, GUIDE_VERSION))
    if length < len(head):
        raise ValueError("length must be at least %d" % len(head))
    rng = random.Random("guide:%s:%s:%d" % (destination, GUIDE_VERSION, seed))
    return head + [rng.choice(_WORDS) for _ in range(length - len(head))]


def trip_context(traveler: int, seed: int) -> List[str]:
    rng = random.Random("trip:%d:%d" % (traveler, seed))
    return tokenize(
        "Traveler T%04d days %d budget %d interests %s %s"
        % (traveler, rng.randint(3, 10), rng.randrange(800, 4000, 100),
           rng.choice(_WORDS), rng.choice(_WORDS))
    )


def _prompt(shared, role, traveler, seed, role_first=False) -> Dict:
    role_tokens = tokenize(ROLES[role])
    head = role_tokens + shared if role_first else shared + role_tokens
    return {"agent_role": role, "prompt": " ".join(head + trip_context(traveler, seed))}


def _mutate(tokens: List[str], index: int, tag: str) -> List[str]:
    out = list(tokens)
    out[index] = tag
    return out


def _case(experiment, variant, destination, shared_tokens, priming, measured) -> Dict:
    return {
        "case_id": "%s-%s" % (experiment, variant),
        "experiment": experiment,
        "variant": variant,
        "guide_id": destination,
        "guide_version": GUIDE_VERSION,
        "shared_tokens": shared_tokens,
        "tokenizer": MOCK_TOKENIZER,
        "priming": priming,
        "measured": measured,
    }


def build_cases(seed: int, lengths=(512, 1024, 2048), reuse_requests: int = 8) -> List[Dict]:
    cases = []
    destination = DESTINATIONS[seed % len(DESTINATIONS)]
    base_len = lengths[1 if len(lengths) > 1 else 0]
    base = shared_prefix(destination, base_len, seed)

    def pair(experiment, variant, primed, probed, role="itinerary", role_first=False):
        cases.append(_case(
            experiment, variant, destination, len(primed),
            [_prompt(primed, "itinerary", 1, seed, role_first)],
            [_prompt(probed, role, 2, seed, role_first)],
        ))

    # A: one plain case; the runner executes every case with cache off and on.
    pair("A", "baseline", base, base)
    for length in lengths:
        shared = shared_prefix(destination, length, seed)
        pair("B", str(length), shared, shared)
    # C: same length, one token changed.
    for name, fraction in (("begin", 0.02), ("middle", 0.5), ("end", 0.98)):
        pair("C", name, base, _mutate(base, int(len(base) * fraction), "CHANGED"))
    # D: second agent has different role instructions.
    pair("D", "guide_first", base, base, role="budget")
    pair("D", "role_first", base, base, role="budget", role_first=True)
    # E: a fraction of requests reuse the primed prefix, the rest are unique.
    for percent in (0, 25, 50, 75, 100):
        reused = round(reuse_requests * percent / 100)
        flags = [True] * reused + [False] * (reuse_requests - reused)
        random.Random("reuse:%d:%d" % (percent, seed)).shuffle(flags)
        measured = [
            _prompt(base if reuse else _mutate(base, 0, "UNIQUE%d" % i),
                    "itinerary", 100 + i, seed)
            for i, reuse in enumerate(flags)
        ]
        cases.append(_case("E", str(percent), destination, len(base),
                           [_prompt(base, "itinerary", 1, seed)], measured))
    return cases
