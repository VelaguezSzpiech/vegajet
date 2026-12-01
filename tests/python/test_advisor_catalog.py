# SPDX-License-Identifier: AGPL-3.0-only
"""The advisor ranks the reference catalog; the two lists must not drift.

`GET /vj/v1/advisor` iterates a literal key list in `cli/ui_api.cpp` because `planning::catalog_model()` is a
lookup, not an enumerator (`include/vegajet/planner.hpp` is frozen for this lane). This test reads both sources
and fails when a key is added, removed or renamed on one side only — otherwise an entry would silently disappear
from the ranking (or the UI would promise a model the planner cannot budget).

Run: python3 -m unittest tests.python.test_advisor_catalog
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / "planner" / "catalog.cpp"
ADVISOR = ROOT / "cli" / "ui_api.cpp"

# planner/catalog.cpp: {"ornith-122b", {"Ornith-122B ...", ...}},
PLANNER_ENTRY = re.compile(r'\{\s*"([a-z0-9][a-z0-9.\-]*)"\s*,\s*\{')
# cli/ui_api.cpp: const char* const kAdvisorCatalog[] = {"a", "b", ...};
ADVISOR_LIST = re.compile(r"kAdvisorCatalog\[\]\s*=\s*\{([^}]*)\}", re.S)
QUOTED = re.compile(r'"([^"]+)"')


class AdvisorCatalogTest(unittest.TestCase):
    def planner_keys(self):
        text = CATALOG.read_text(encoding="utf-8")
        body = text[text.index("catalog_model") : text.index("Error inventory")]
        return [m.group(1) for m in PLANNER_ENTRY.finditer(body)]

    def advisor_keys(self):
        text = ADVISOR.read_text(encoding="utf-8")
        match = ADVISOR_LIST.search(text)
        if match is None:
            self.fail("kAdvisorCatalog is missing from cli/ui_api.cpp")
        return QUOTED.findall(match.group(1))

    def test_the_planner_catalog_is_not_empty(self):
        keys = self.planner_keys()
        self.assertGreaterEqual(len(keys), 1)
        self.assertEqual(len(keys), len(set(keys)), "duplicate key in planner/catalog.cpp")

    def test_advisor_ranks_every_planner_entry_once(self):
        planner = self.planner_keys()
        advisor = self.advisor_keys()
        self.assertEqual(len(advisor), len(set(advisor)), "duplicate key in kAdvisorCatalog")
        self.assertEqual(sorted(advisor), sorted(planner),
                         "cli/ui_api.cpp kAdvisorCatalog and planner/catalog.cpp disagree")

    def test_advisor_keys_stay_in_catalog_order(self):
        self.assertEqual(self.advisor_keys(), self.planner_keys(),
                         "kAdvisorCatalog should list the catalog in planner/catalog.cpp order")


if __name__ == "__main__":
    unittest.main()
