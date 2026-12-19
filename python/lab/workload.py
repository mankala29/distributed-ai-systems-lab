"""Seeded synthetic travel workload and the POC 01 prefix cases (experiments A-E).

Prompts are lists of tokens from a codec, so prefix lengths are exact in that
codec's tokens. Prompts are raw completions: no chat template is applied.
"""

import random
from typing import Dict, List

DESTINATIONS = ("japan", "italy", "portugal")
GUIDE_VERSION = "2"

COMMON = "You are a travel planning assistant. All places and prices here are fictional."
ROLES = {
    "itinerary": " Role: itinerary agent. Propose activities and a day by day schedule.",
    "budget": " Role: budget agent. Estimate transport and accommodation costs.",
}
_PLACES = "harbor temple market museum garden station district coast hill old-town gallery park".split()
_TRAITS = "quiet crowded lively historic small popular restored hidden".split()
_DETAILS = (
    "opens early in the morning", "is best visited on foot", "has a short ferry link",
    "hosts an evening food tour", "sells a combined rail ticket", "closes on Mondays",
    "is a ten minute walk from the station", "offers a guided walking route",
)


class MockCodec:
    """One whitespace-separated word is one token. Says nothing about a real model."""

    name = "mock_whitespace_v2"

    def encode(self, text: str) -> List:
        return text.split()

    def render(self, tokens):
        """(rendered_prompt, prompt_token_ids) for an InferenceRequest."""
        return " ".join(tokens), None

    def markers(self, count: int, avoid) -> List:
        """`count` distinct tokens that differ from `avoid`."""
        return ["CHANGED%d" % i for i in range(count)]


def guide_text(destination: str, sentences: int, seed: int) -> str:
    """A longer guide starts with every shorter one for the same seed."""
    rng = random.Random("guide:%s:%s:%d" % (destination, GUIDE_VERSION, seed))
    head = "%s Guide: %s version %s." % (COMMON, destination, GUIDE_VERSION)
    body = (
        " The %s %s in area %d %s." % (
            rng.choice(_TRAITS), rng.choice(_PLACES), rng.randint(1, 99), rng.choice(_DETAILS))
        for _ in range(sentences)
    )
    return head + "".join(body)


def shared_prefix(destination: str, length: int, seed: int, codec=None) -> List:
    """Common instruction plus guide, exactly `length` tokens."""
    codec = codec or MockCodec()
    # Every sentence is at least one token, so `length` sentences are enough.
    tokens = codec.encode(guide_text(destination, length, seed))
    return tokens[:length]


def trip_facts(traveler: int, seed: int) -> Dict:
    rng = random.Random("trip:%d:%d" % (traveler, seed))
    return {"traveler": traveler, "days": rng.randint(3, 10), "budget": rng.randrange(800, 4000, 100),
            "places": (rng.choice(_PLACES), rng.choice(_PLACES))}


def trip_text(traveler: int, seed: int) -> str:
    facts = trip_facts(traveler, seed)
    return (" Traveler T%04d stays %d days with a budget of %d and likes the %s and the %s."
            " Suggested plan:" % ((facts["traveler"], facts["days"], facts["budget"]) + facts["places"]))


def build_cases(seed: int, lengths=(512, 1024, 2048), reuse_requests: int = 8, codec=None) -> List[Dict]:
    codec = codec or MockCodec()
    destination = DESTINATIONS[seed % len(DESTINATIONS)]
    base = shared_prefix(destination, lengths[1 if len(lengths) > 1 else 0], seed, codec)
    cases = []

    def prompt(shared, role, traveler, role_first=False):
        role_tokens = codec.encode(ROLES[role])
        head = role_tokens + shared if role_first else shared + role_tokens
        return {"agent_role": role, "tokens": head + codec.encode(trip_text(traveler, seed))}

    def mutate(tokens, index, marker):
        out = list(tokens)
        out[index] = marker
        return out

    def add(experiment, variant, shared_tokens, priming, measured):
        cases.append({
            "case_id": "%s-%s" % (experiment, variant),
            "experiment": experiment,
            "variant": variant,
            "guide_id": destination,
            "guide_version": GUIDE_VERSION,
            "shared_tokens": shared_tokens,
            "tokenizer": codec.name,
            "priming": priming,
            "measured": measured,
        })

    def pair(experiment, variant, primed, probed, role="itinerary", role_first=False):
        add(experiment, variant, len(primed),
            [prompt(primed, "itinerary", 1, role_first)],
            [prompt(probed, role, 2, role_first)])

    # A: one plain case; the runner executes every case with cache off and on.
    pair("A", "baseline", base, base)
    for length in lengths:
        shared = shared_prefix(destination, length, seed, codec)
        pair("B", str(length), shared, shared)
    # C: same length, one token changed.
    for name, fraction in (("begin", 0.02), ("middle", 0.5), ("end", 0.98)):
        index = int(len(base) * fraction)
        pair("C", name, base, mutate(base, index, codec.markers(1, base[index])[0]))
    # D: second agent has different role instructions.
    pair("D", "guide_first", base, base, role="budget")
    pair("D", "role_first", base, base, role="budget", role_first=True)
    # E: a fraction of requests reuse the primed prefix, the rest are unique.
    unique = codec.markers(reuse_requests, base[0])
    for percent in (0, 25, 50, 75, 100):
        reused = round(reuse_requests * percent / 100)
        flags = [True] * reused + [False] * (reuse_requests - reused)
        random.Random("reuse:%d:%d" % (percent, seed)).shuffle(flags)
        add("E", str(percent), len(base), [prompt(base, "itinerary", 1)], [
            prompt(base if reuse else mutate(base, 0, unique[i]), "itinerary", 100 + i)
            for i, reuse in enumerate(flags)
        ])
    return cases
