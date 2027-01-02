"""Pure sample-state tests; no probes, services, trips or hardware calls."""
import unittest
from vrmem1_watch import Mapper, parse, update_sample, MATCH_SAMPLES

HOT = "<machine-id>"
DEVS = {"<pci-0c>": ("<machine-id>", (45.0, 49.0, 46.0)),
        "<pci-45>": ("<machine-id>", (40.0, 44.0, 41.0)),
        "<pci-48>": (HOT, (52.0, 58.0, 54.0))}


class ParseTest(unittest.TestCase):
    def test_malformed_lines_are_ignored(self):
        for line in ("", "Attaching 2 probes...", "1 91", "1 91 2 3", "1 0 1 2 3", "1 251 1 2 3", "1 -5 1 2 3"):
            self.assertIsNone(parse(line))
        self.assertEqual(parse("77 29 45 49 46"), ("77", 29, (45, 49, 46)))

    def test_cool_cards_reading_28_to_31_parse(self):
        self.assertEqual(parse("5 28 40 44 41")[1], 28)


class MapperTest(unittest.TestCase):
    def feed(self, m, n=MATCH_SAMPLES):
        for _ in range(n):
            m.observe("a", (45, 49, 46), DEVS)
            m.observe("b", (40, 44, 41), DEVS)
            m.observe("c", (52, 58, 54), DEVS)

    def test_maps_handles_by_temperature(self):
        m = Mapper(); self.feed(m)
        self.assertEqual(m.uid_of("c"), HOT)
        self.assertEqual(m.uid_of("a"), "<machine-id>")
        self.assertTrue(m.resolved(["a", "b", "c"]))

    def test_unresolved_before_enough_samples(self):
        m = Mapper(); self.feed(m, MATCH_SAMPLES - 1)
        self.assertIsNone(m.uid_of("c"))
        self.assertFalse(m.resolved(["a", "b", "c"]))

    def test_ambiguous_identical_temps_stay_unresolved(self):
        m = Mapper()
        same = {k: (u, (45.0, 49.0, 46.0)) for k, (u, _) in DEVS.items()}
        for _ in range(MATCH_SAMPLES):
            m.observe("a", (45, 49, 46), same)
        self.assertIsNone(m.uid_of("a"))


class TripTest(unittest.TestCase):
    def test_only_watched_card_trips_and_cool_cards_do_not_choke(self):
        latest, high = {}, {}
        watched = lambda h: h == "c"
        for t in range(3):
            self.assertIsNone(update_sample("a", 29, latest, high, t, 128, 3, watched))
            self.assertIsNone(update_sample("b", 200, latest, high, t + .1, 128, 3, watched))  # unwatched: ignored
            self.assertEqual(update_sample("c", 130, latest, high, t + .2, 128, 3, watched), (130, t == 2))

    def test_fail_safe_trips_on_any_card_when_unmapped(self):
        latest, high = {}, {}
        res = [update_sample("x", 129, latest, high, t, 128, 3, lambda h: True) for t in range(3)]
        self.assertEqual(res[-1], (129, True))

    def test_own_cool_sample_resets_count(self):
        latest, high = {}, {}
        w = lambda h: True
        update_sample("c", 130, latest, high, 0, 128, 3, w)
        update_sample("c", 130, latest, high, 1, 128, 3, w)
        update_sample("c", 112, latest, high, 2, 128, 3, w)
        self.assertEqual(update_sample("c", 130, latest, high, 3, 128, 3, w), (130, False))


if __name__ == "__main__":
    unittest.main()
