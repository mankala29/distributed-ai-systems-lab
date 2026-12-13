from lab.story import MOMENTS, build_story
from lab.workload import MockCodec


def test_every_moment_happens_once_and_asks_about_the_same_guide():
    steps = build_story(MockCodec(), 11, 64, 32, crowd=3)
    drawn = [(phase, tokens) for phase, tokens in steps if phase in dict(MOMENTS)]
    assert [phase for phase, _ in drawn] == [phase for phase, _ in MOMENTS]
    assert all(tokens[:64] == drawn[0][1][:64] for _, tokens in drawn)
    assert sum(phase == "other" for phase, _ in steps) == 6
