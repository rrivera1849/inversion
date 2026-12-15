import re
from pathlib import Path

import yaml

from paraphrase_inversion.inverter import MANIFEST


def test_citation_and_links():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    citation = yaml.safe_load((root / "CITATION.cff").read_text())
    preferred = citation["preferred-citation"]
    assert preferred["doi"] == MANIFEST["doi"] and MANIFEST["doi"] in readme
    assert preferred["title"] in readme
    assert citation["repository-code"] == MANIFEST["code"]
    assert MANIFEST["default"] in MANIFEST["models"]
    for spec in [*MANIFEST["models"].values(), MANIFEST["ranker"], MANIFEST["base"]]:
        assert re.fullmatch("[0-9a-f]{40}", spec["revision"])
        assert spec["id"] in readme
    for link in re.findall(r"\]\(([^)]+)\)", readme):
        if not link.startswith(("https://", "#")):
            assert (root / link.split("#")[0]).is_file()
