"""Checks that the research index and status page point at records that exist.

The research README is the register of every landed record. A record link that
points at a renamed or deleted file is stale, and a record that is not linked at
all is invisible. These checks are local-file only; they never touch the network.
"""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = REPO_ROOT / "docs" / "research"
README = RESEARCH / "README.md"
STATUS = RESEARCH / "STATUS.md"
RECORDS = RESEARCH / "records"

LINK_RE = re.compile(r"\]\(([^)]+)\)")


def local_targets(markdown: Path) -> list[str]:
    """Relative link targets in a Markdown file, without anchors or URLs."""
    targets = []
    for raw in LINK_RE.findall(markdown.read_text(encoding="utf-8")):
        target = raw.split("#", 1)[0].strip()
        if not target or "://" in target or target.startswith(("mailto:", "#")):
            continue
        targets.append(target)
    return targets


def broken_links(markdown: Path) -> list[str]:
    """Relative link targets that do not resolve from the file's directory."""
    base = markdown.parent
    return [target for target in local_targets(markdown) if not (base / target).exists()]


def unindexed_records(readme: Path = README, records: Path = RECORDS) -> list[str]:
    """Record filenames that the index never mentions."""
    text = readme.read_text(encoding="utf-8")
    return sorted(path.name for path in records.glob("*.md") if path.name not in text)


class ResearchIndexTest(unittest.TestCase):
    def test_readme_links_resolve(self) -> None:
        self.assertEqual(broken_links(README), [])

    def test_status_links_resolve(self) -> None:
        self.assertEqual(broken_links(STATUS), [])

    def test_every_record_is_indexed(self) -> None:
        self.assertEqual(unindexed_records(), [])

    def test_a_stale_record_link_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "records").mkdir()
            (root / "records" / "present.md").write_text("# present\n", encoding="utf-8")
            readme = root / "README.md"
            readme.write_text(
                "[present](records/present.md)\n[stale](records/renamed-away.md)\n",
                encoding="utf-8",
            )
            self.assertEqual(broken_links(readme), ["records/renamed-away.md"])

    def test_a_record_missing_from_the_index_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "records").mkdir()
            (root / "records" / "present.md").write_text("# present\n", encoding="utf-8")
            (root / "records" / "forgotten.md").write_text("# forgotten\n", encoding="utf-8")
            readme = root / "README.md"
            readme.write_text("[present](records/present.md)\n", encoding="utf-8")
            self.assertEqual(unindexed_records(readme, root / "records"), ["forgotten.md"])


if __name__ == "__main__":
    unittest.main()
