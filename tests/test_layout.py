"""Layout-level guards for the panohead capture.

These are cheap structural tests, not image tests: they lock the rules that
decide which pairs get attempted and which images are treated as a known
ring.  Losing either one is silent -- the panorama still renders, it just
stops being self-consistent.
"""
from panostitch2.camera import known_ring_layout
from panostitch2.config import StitchConfig
from panostitch2.matcher import candidate_pairs


def test_known_ring_layout_accepts_every_polar_variant():
    cfg = StitchConfig(capture_layout="ring6_zenith_nadir")
    for count in (6, 8, 9, 10):
        assert known_ring_layout(range(count), cfg), count
    assert not known_ring_layout(range(7), cfg), "7 is not a defined layout"


def test_ring_closure_is_always_attempted():
    """1-6 closes the ring; without it the ring rests on the 60-degree prior.

    The pair is weak (thin texture at the portrait edge), so it only verifies
    through the relaxed retry path.  That path is keyed off the known layout,
    which is exactly why the ten-image layout must be recognised.
    """
    for count in (6, 8, 9, 10):
        pairs = candidate_pairs(count, "ring6_zenith_nadir")
        assert (0, 5) in pairs, count


def test_impossible_pairs_are_skipped():
    pairs = candidate_pairs(10, "ring6_zenith_nadir")
    assert (0, 3) not in pairs, "ring frames 180 degrees apart cannot overlap"
    assert (6, 7) not in pairs, "zenith and nadir point opposite ways"
    assert (6, 9) not in pairs, "zenith and the floor patch cannot overlap"


def test_unknown_layout_attempts_everything():
    assert candidate_pairs(10, "auto") is None
