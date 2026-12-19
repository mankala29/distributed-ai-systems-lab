"""Two small synthetic tools for the agents experiment. Plain functions, no network.

The loop calls them and adds their results to the conversation. Nothing here touches
files or runs untrusted code, which is why no sandbox is needed yet.
"""

import random

from .workload import _PLACES


def opening_hours(place: str, seed: int) -> str:
    rng = random.Random("hours:%s:%d" % (place, seed))
    return "The %s opens at %d:00 and closes at %d:00." % (place, rng.randint(7, 10), rng.randint(16, 20))


def estimate_cost(days: int, budget: int, seed: int) -> str:
    rng = random.Random("cost:%d:%d:%d" % (days, budget, seed))
    transport = rng.randrange(100, 400, 10)
    stay = days * rng.randrange(60, 160, 10)
    total = transport + stay
    verdict = ("within the budget of %d" % budget if total <= budget
               else "over the budget of %d by %d" % (budget, total - budget))
    return "Transport %d plus %d nights at %d total %d, %s." % (transport, days, stay // days, total, verdict)


def _place(reply: str, facts: dict) -> str:
    words = reply.lower().replace(",", " ").replace(".", " ").split()
    return next((w for w in words if w in _PLACES), facts["places"][0])


def ticket_price(reply: str, facts: dict, seed: int, people: int = 2) -> str:
    """Ticket cost for the place the reply names. The total is computed, not guessed."""
    place = _place(reply, facts)
    each = random.Random("ticket:%s:%d" % (place, seed)).randrange(6, 21, 2)
    return "Tickets for the %s are $%d each, so $%d for %d people." % (place, each, each * people, people)


def run_tools(reply: str, facts: dict, seed: int) -> list:
    """[(tool name, result)] to run after an itinerary reply."""
    place = _place(reply, facts)
    return [("opening_hours", opening_hours(place, seed)),
            ("estimate_cost", estimate_cost(facts["days"], facts["budget"], seed))]
