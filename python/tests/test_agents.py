from lab.agents import AGENTS, first_line
from lab.tools import run_tools
from lab.workload import MockCodec, trip_facts, trip_text, shared_prefix

CODEC = MockCodec()
GUIDE = shared_prefix("japan", 64, 11, CODEC)
TRIP = CODEC.encode(trip_text(1, 11))
ITIN, BUDGET = AGENTS


def test_shared_layout_extends_the_previous_prompt():
    first = ITIN.prompt(CODEC, "shared", GUIDE, TRIP, [])
    transcript = [(ITIN.label, "Visit the market."), ("Tool opening_hours:", "The market opens at 8:00.")]
    second = BUDGET.prompt(CODEC, "shared", GUIDE, TRIP, transcript)
    assert second[:len(first)] == first


def test_private_layout_starts_differently_for_each_agent():
    one = ITIN.prompt(CODEC, "private", GUIDE, TRIP, [])
    two = BUDGET.prompt(CODEC, "private", GUIDE, TRIP, [])
    assert one[:3] != two[:3]


def test_tools_are_deterministic_and_use_the_trips_own_numbers():
    facts = trip_facts(1, 11)
    first = run_tools("Day one: visit the harbor, then the museum.", facts, 11)
    assert first == run_tools("Day one: visit the harbor, then the museum.", facts, 11)
    assert "harbor" in first[0][1] and str(facts["budget"]) in first[1][1]
    assert "Tokyo" not in first[0][1]


def test_trip_text_is_unchanged_by_the_facts_helper():
    assert trip_text(3, 11).startswith(" Traveler T0003 stays ") and trip_text(3, 11).endswith(" Suggested plan:")


def test_reply_is_the_first_line():
    assert first_line("  Day one.\nBudget agent: nope") == "Day one."
    assert first_line("   ") == "(no answer)"


def test_demo_helpers():
    from lab.demo import short
    assert short("a" * 200).endswith("…") and len(short("a" * 200)) == 78
    assert short("hello") == "hello"
