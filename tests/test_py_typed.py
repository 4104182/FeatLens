"""PEP 561 py.typed marker must exist, be packaged, and be noted in CHANGELOG.md."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _featlens_package_data() -> list[str]:
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        section = re.search(
            r"^\[tool\.setuptools\.package-data\]\s*\n(.*?)(?=^\[|\Z)",
            text,
            re.MULTILINE | re.DOTALL,
        )
        if not section:
            return []
        match = re.search(r"^featlens\s*=\s*\[(.*?)\]", section.group(1), re.MULTILINE)
        if not match:
            return []
        return [a or b for a, b in re.findall(r'"([^"]+)"|\'([^\']+)\'', match.group(1))]
    with open(ROOT / "pyproject.toml", "rb") as fh:
        data = tomllib.load(fh)
    return data.get("tool", {}).get("setuptools", {}).get("package-data", {}).get("featlens", [])


class TestPyTypedMarker(unittest.TestCase):
    def test_marker_exists_and_is_empty(self):
        marker = ROOT / "featlens" / "py.typed"
        self.assertTrue(marker.is_file(), "featlens/py.typed is missing")
        self.assertEqual(marker.stat().st_size, 0, "featlens/py.typed must be empty")

    def test_pyproject_declares_package_data(self):
        self.assertIn(
            "py.typed",
            _featlens_package_data(),
            "pyproject.toml must include 'py.typed' under [tool.setuptools.package-data].featlens",
        )

    def test_changelog_unreleased_mentions_py_typed(self):
        text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
        unreleased = re.search(
            r"^## \[Unreleased\]\s*\n(.*?)(?=^## \[|\Z)",
            text,
            re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(unreleased, "CHANGELOG.md missing [Unreleased] section")
        self.assertIn("py.typed", unreleased.group(1))


if __name__ == "__main__":
    unittest.main()
