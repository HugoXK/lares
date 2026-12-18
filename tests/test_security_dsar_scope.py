"""SECURITY.md states the DSAR scope the inventory actually carries.

The narrative is the security-facing half of #120 G3 and ``lares.dsar`` the
machine half; these cases keep the section, its ADR links and its retained
tables in step with that inventory.
"""

import pathlib
import unittest

from lares import dsar

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECURITY = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
HEADING = "## Data subject requests (DSAR)"
ADRS = ("docs/adr/0002-webhook-payload-erase.md",
        "docs/adr/0018-lar-state-dsar-scope.md")


def _section() -> str:
    start = SECURITY.index(HEADING)
    end = SECURITY.find("\n## ", start + 1)
    return SECURITY[start:] if end == -1 else SECURITY[start:end]


class DsarScopeDocsTests(unittest.TestCase):
    def test_section_exists_and_names_its_categories(self):
        self.assertEqual(SECURITY.count(HEADING), 1)
        body = _section()
        for heading in ("### Erased", "### Exported", "### Retained", "### Out of scope"):
            self.assertIn(heading, body)
        self.assertNotIn("still open in #120 G3", SECURITY)

    def test_inventory_and_guards_are_named(self):
        body = _section()
        for name in (
            "ERASE_COVERED",
            "ERASE_EXEMPTIONS",
            "EXPORT_SECTIONS",
            "EXPORT_EXEMPTIONS",
            "ERASE_WITHOUT_EXPORT",
        ):
            self.assertIn(name, body)
        self.assertIn("tests/test_dsar_coverage.py", body)
        self.assertIn("/v1/dsar/:userId/export", body)
        self.assertIn("/v1/dsar/:userId/erase", body)

    def test_retained_reasons_and_resolving_adr_links(self):
        body = _section()
        for token in (
            "dsar.erased",
            "auth.session.issued",
            "audit_ledger",
            "webhook_events",
            "lar_state",
            "truncated",
            "exemptions",
        ):
            self.assertIn(token, body)
        for adr in ADRS:
            self.assertIn(adr, body)
            self.assertTrue((ROOT / adr).is_file(), adr)

    def test_retained_tables_are_inventoried(self):
        # "retained" is not "exempt": webhook_events keeps its dedupe row, but
        # erase still covers it by stubbing the payload.
        self.assertIn("lar_state", dsar.ERASE_EXEMPTIONS)
        self.assertIn("audit_ledger", dsar.ERASE_EXEMPTIONS)
        self.assertIn("webhook_events", dsar.ERASE_COVERED)
        self.assertNotIn("lar_state", dsar.ERASE_COVERED)
        self.assertNotIn("lar_state", dsar.EXPORT_SECTIONS)

    def test_legal_and_tenant_wide_work_is_out_of_scope(self):
        body = _section()
        for token in ("Retention schedules", "legal basis", "cross-border", "#67"):
            self.assertIn(token, body)


if __name__ == "__main__":
    unittest.main()