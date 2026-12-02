# SPDX-License-Identifier: AGPL-3.0-only
"""Static checks for the VJ-215 web UI.

The UI is plain HTML/CSS/JS with no build step, so these tests are the build step:

  * the three assets exist, are non-empty, carry the SPDX header and are referenced by index.html;
  * index.html loads no external resource (no CDN, no inline script or style, so the CSP holds);
  * form controls have ids and matching <label for=...> elements;
  * stylesheet supports light and dark through prefers-color-scheme and has a visible focus style;
  * every route literal used by app.js also exists as a string in core/server.cpp, and the routes the
    UI promises are all present.

Run: python3 -m unittest tests.python.test_ui_static
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UI = ROOT / "ui"
SERVER = ROOT / "core" / "server.cpp"

# Quotes around a path literal: "/health", '/v1/models', `/metrics`.
ROUTE_LITERAL = re.compile(r"""(['"`])(/[A-Za-z0-9][^'"`\s]*)\1""")
REQUIRED_ROUTES = {"/health", "/v1/models", "/v1/chat/completions", "/metrics",
                   "/vj/v1/rig", "/vj/v1/plan", "/vj/v1/advisor"}


class UiAssetsTest(unittest.TestCase):
    def test_assets_exist_and_are_not_empty(self):
        for name in ("index.html", "app.js", "style.css"):
            path = UI / name
            self.assertTrue(path.is_file(), f"missing ui/{name}")
            self.assertGreater(path.stat().st_size, 0, f"empty ui/{name}")

    def test_assets_carry_the_license_header(self):
        for name in ("index.html", "app.js", "style.css"):
            text = (UI / name).read_text(encoding="utf-8")
            self.assertIn("SPDX-License-Identifier: AGPL-3.0-only", text, f"ui/{name} lacks SPDX header")

    def test_index_references_the_assets(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        self.assertIn('href="style.css"', html)
        self.assertIn('src="app.js"', html)
        self.assertIn('<html lang="', html)
        self.assertIn('name="viewport"', html)
        self.assertIn('href="#main"', html)  # skip link
        self.assertIn("<main", html)

    def test_index_has_no_external_or_inline_code(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        for match in re.finditer(r'(?:src|href)="([^"]+)"', html):
            target = match.group(1)
            self.assertFalse(
                target.startswith(("http://", "https://", "//")),
                f"index.html loads an external resource: {target}",
            )
        self.assertNotRegex(html, r"(?i)cdn\.")
        self.assertNotRegex(html, r"<style\b")
        self.assertNotRegex(html, r"<script(?![^>]*\bsrc=)[^>]*>", "inline script breaks the CSP")
        self.assertNotRegex(html, r"\son[a-z]+\s*=", "inline event handler breaks the CSP")

    def test_form_controls_are_labelled(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        controls = re.findall(r"<(?:input|textarea|select)\b[^>]*>", html)
        self.assertTrue(controls)
        for tag in controls:
            id_match = re.search(r'\bid="([^"]+)"', tag)
            self.assertIsNotNone(id_match, f"unlabelled control: {tag}")
            self.assertIn(f'for="{id_match.group(1)}"', html, f"no <label for> for #{id_match.group(1)}")

    def test_app_references_existing_element_ids(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        js = (UI / "app.js").read_text(encoding="utf-8")
        ids = set(re.findall(r'\$\(\s*"([A-Za-z0-9_-]+)"\s*\)', js))
        ids |= set(re.findall(r'"?id"\s*:\s*"([A-Za-z0-9_-]+)"', js))
        self.assertTrue(ids)
        for element_id in sorted(ids):
            self.assertIn(f'id="{element_id}"', html, f"app.js uses #{element_id}, missing in index.html")

    def test_stylesheet_supports_both_color_schemes(self):
        css = (UI / "style.css").read_text(encoding="utf-8")
        self.assertIn("prefers-color-scheme: dark", css)
        self.assertIn(":focus-visible", css)
        self.assertIn("prefers-reduced-motion", css)

    def test_advisor_pane_renders_the_ranked_catalog(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        js = (UI / "app.js").read_text(encoding="utf-8")
        pane = html[html.index('id="page-advisor"') : html.index('id="page-plan"')]
        # A table the script fills, a form it submits, and a live region for the node's answer.
        self.assertIn('id="advisor-rank"', pane)
        self.assertIn("<thead>", pane)
        for heading in ("Rank", "Model", "Quant", "VRAM GB", "tok/s", "Why"):
            self.assertIn(f">{heading}</th>", pane)
        self.assertIn('id="advisor-form"', pane)
        self.assertIn('id="advisor-cards"', pane)
        self.assertIn('id="advisor-ctx"', pane)
        self.assertIn('role="status"', pane)
        self.assertIn('role="alert"', pane)
        # The pane reads the route and builds its query without inline script.
        self.assertIn("ROUTES.advisor", js)
        self.assertRegex(js, r"advisor-rank")
        self.assertNotRegex(html, r"\son[a-z]+\s*=", "inline event handler breaks the CSP")

    def test_plan_pane_plans_live_from_a_slider(self):
        js = (UI / "app.js").read_text(encoding="utf-8")
        html = (UI / "index.html").read_text(encoding="utf-8")
        pane = html[html.index('id="page-plan"') : html.index('id="page-chat"')]
        # B5 step 7: a labelled, keyboard-operable range slider with a live value, not a number box.
        self.assertIn('id="plan-slider"', pane)
        self.assertIn('type="range"', pane)
        # One integer per power-of-two step, 2K .. 128K (2^11 .. 2^17).
        self.assertIn('min="0" max="6" step="1"', pane)
        self.assertIn('<label for="plan-slider">', pane)
        self.assertIn('id="plan-slider-value"', pane)
        self.assertIn("aria-valuetext", pane)
        self.assertNotIn('id="plan-ctx"', pane)
        # The per-card bar and the two tables the reply updates without a reload.
        self.assertIn('id="plan-bars"', pane)
        self.assertIn('id="plan-cards-table"', pane)
        # The slider re-plans on input, debounced, through the existing POST; an older reply is discarded.
        self.assertIn('addEventListener("input"', js)
        self.assertIn("planTimer", js)
        self.assertRegex(js, r"setTimeout\(\(\) => \{[\s\S]*?loadPlan\(\);[\s\S]*?\}, 150\)")
        start = js.index("async function loadPlan(")
        block = js[start : js.index("async function ", start + 10)]
        self.assertIn('method: "POST"', block)
        self.assertIn("ROUTES.plan", block)
        # Only the fields the server accepts: a stray key would be a 400, not a silent no-op.
        self.assertIn("JSON.stringify({ cards: cards, context: Number(ctx) })", block)
        self.assertIn('headers: { "Content-Type": "application/json" }', block)
        self.assertIn("state.planShown", block)  # sequence-number guard
        self.assertIn("planCardBars", block)

    def test_advisor_goal_filter_and_download_action(self):
        html = (UI / "index.html").read_text(encoding="utf-8")
        js = (UI / "app.js").read_text(encoding="utf-8")
        pane = html[html.index('id="page-advisor"') : html.index('id="page-plan"')]
        # B5 step 6: the goal filter and the per-row download action.
        self.assertIn('id="advisor-goal"', pane)
        self.assertIn('<label for="advisor-goal">', pane)
        self.assertIn(">Action</th>", pane)
        self.assertIn('id="advisor-jobs"', pane)
        self.assertIn("params.goal = goal", js)
        self.assertIn("startDownload(entry, cards)", js)
        self.assertIn('action: "pull", model_id: entry.id', js)
        self.assertIn("ROUTES.advisorJobs", js)
        # The poll reads GET /vj/v1/advisor/jobs/<id> and stops at the node's terminal "served".
        self.assertIn('job.state === "served"', js)
        self.assertRegex(js, r"ROUTES\.advisorJobs \+ \"/\" \+ encodeURIComponent\(record\.id\)")
        self.assertIn("setTimeout(() => pollJob(record), 1000)", js)

    def test_narrow_layout_stacks_tables(self):
        css = (UI / "style.css").read_text(encoding="utf-8")
        # B5 step 10: at 400 px every table row becomes label: value, so only code blocks may scroll.
        self.assertIn("@media (max-width: 480px)", css)
        narrow = css[css.index("@media (max-width: 480px)") :]
        narrow = narrow[: narrow.index("\n}\n") + 3]
        self.assertIn(".table-wrap", narrow)
        self.assertIn("overflow-x: visible", narrow)
        self.assertIn("display: block", narrow)
        self.assertIn("attr(data-label)", narrow)
        self.assertRegex((UI / "app.js").read_text(encoding="utf-8"), r"data-label")
        self.assertIn('.snippet pre', css)  # code blocks keep their own overflow-x: auto


class UiRoutesTest(unittest.TestCase):
    def setUp(self):
        self.server = SERVER.read_text(encoding="utf-8")
        self.js = (UI / "app.js").read_text(encoding="utf-8")
        self.routes = {match.group(2) for match in ROUTE_LITERAL.finditer(self.js)}

    def test_required_routes_are_used(self):
        missing = REQUIRED_ROUTES - self.routes
        self.assertFalse(missing, f"app.js no longer uses: {sorted(missing)}")

    def test_advisor_jobs_route_reaches_the_job_store(self):
        # The literal in app.js is the store's base path; core/server.cpp routes the family, not this string.
        self.assertIn("/vj/v1/advisor/jobs", self.routes)
        self.assertIn('"/vj/v1/advisor/jobs"', self.server)
        for name in ("cli/ui_api.cpp",):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn('"/vj/v1/advisor/jobs"', text)
            self.assertIn('"served"', text)  # the terminal download state the UI waits for

    def test_every_route_used_exists_in_the_server(self):
        for route in sorted(self.routes):
            self.assertIn(f'"{route}"', self.server, f"route {route} used by the UI is not in core/server.cpp")

    def test_no_route_literal_points_at_a_static_file(self):
        # Static files are relative references in index.html; the JS must not invent server paths.
        for route in sorted(self.routes):
            self.assertFalse(route.endswith((".html", ".js", ".css")), f"unexpected asset route {route}")


if __name__ == "__main__":
    unittest.main()
