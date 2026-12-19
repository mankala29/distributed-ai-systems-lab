from lab.chat_agents import (AGENTS, build_prompt, default_guide, description, parse_facts,
                             run_conversation, tidy)
from lab.contracts import Usage


class FakeBackend:
    """Replies with its turn number and records every request."""

    def __init__(self):
        self.requests = []

    def reset_cache(self):
        return True

    def infer(self, request):
        self.requests.append(request)
        yield "reply %d." % len(self.requests)
        yield Usage(prompt_tokens=100, completion_tokens=2, observed_cached_tokens=64)


def test_shared_prompts_extend_each_other_and_private_ones_do_not():
    for layout, shared in (("shared", True), ("private", False)):
        backend, events = FakeBackend(), []
        run_conversation(backend, ("m", "1"), layout, "GUIDE", "Plan 3 days. Budget 900.", 2, 20,
                         events.append)
        prompts = [r.rendered_prompt for r in backend.requests]
        assert len(prompts) == 4 and all(r.stop == ("\n",) for r in backend.requests)
        assert (prompts[0].split("\n")[0] == prompts[1].split("\n")[0]) == shared
        # From turn 2 on, a shared prompt begins with the previous one, up to its closing goal line.
        previous = prompts[1].rsplit("\nNext message, from", 1)[0]
        assert prompts[2].startswith(previous) == shared


def test_events_stream_in_order_and_tools_follow_the_first_friend():
    events = []
    run_conversation(FakeBackend(), ("m", "1"), "shared", "GUIDE", "Plan 3 days. Budget 900.", 1, 20,
                     events.append)
    kinds = [e["type"] for e in events]
    assert kinds == ["turn_start", "first_token", "token", "turn_end", "tool", "tool",
                     "turn_start", "first_token", "token", "turn_end"]
    assert events[3]["cached_tokens"] == 64 and "900" in events[5]["result"]
    assert events[4]["label"] == "Opening hours"


def test_the_chat_log_ends_with_the_speakers_name_and_reads_like_texting():
    sam, priya = AGENTS
    prompt = build_prompt("shared", priya, "NOTES", "Plan 3 days.", ["Sam: Let's go.", "(Cost check: ok)"], turn=1)
    assert "Chat:\nSam: Let's go.\n(Cost check: ok)\n\nNext message, from Priya. Priya should ask one pointed" in prompt
    assert prompt.endswith(".\nPriya:")
    assert "itinerary" not in prompt.lower() and "agent" not in prompt.lower()
    assert description("private", sam).startswith("Sam is planning a trip with a friend, Priya.")


def test_tidy_keeps_one_whole_message():
    assert tidy("Sam: Sounds great! Let's start at the market. And then we could", "Sam") == "Sounds great! Let's start at the market."
    assert tidy("Fine.\nPriya: next line", "Sam") == "Fine."
    assert tidy("   ", "Sam") == "(no answer)"
    assert tidy('"Hi! Want to go? It is cheap. Really cheap."', "Sam") == "Hi! Want to go?"
    assert tidy("Just one thought here.", "Sam") == "Just one thought here."
    assert tidy("What time? (That would be 10:00.", "Priya") == "What time?"


def test_default_guide_is_plain_text():
    guide = default_guide()
    assert "area" not in guide and "version" not in guide and len(guide) < 12000


def test_facts_are_read_or_assumed():
    assert parse_facts("Plan 7 days in the old-town. Budget 3,500") == {
        "days": 7, "budget": 3500, "places": ("old-town", "old-town"), "assumed": []}
    assert parse_facts("somewhere nice")["assumed"] == ["days", "budget"]


def test_pace_waits_between_turns_but_not_before_the_first():
    pauses, events = [], []
    run_conversation(FakeBackend(), ("m", "1"), "shared", "GUIDE", "Plan 3 days. Budget 900.", 2, 20,
                     events.append, pace=1.0, sleep=pauses.append)
    assert len(pauses) == 3 * 4 and set(pauses) == {0.25}  # three gaps between four turns
    quiet = []
    run_conversation(FakeBackend(), ("m", "1"), "shared", "GUIDE", "Plan 3 days.", 1, 20,
                     events.append, sleep=quiet.append)
    assert quiet == []
