import tomllib
from pathlib import Path

from packaging.requirements import Requirement


def test_wheel_and_pack_require_inference_with_sampling_seed() -> None:
    root = Path(__file__).parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    pack = tomllib.loads((root / "dinkster-pack.toml").read_text(encoding="utf-8"))["pack"]
    for requirements in (project["dependencies"], pack["requires"]):
        (inference,) = [r for r in map(Requirement, requirements) if r.name == "dinkster-inference"]
        assert inference.marker is None
        assert "0.1.21" not in inference.specifier
        assert "0.1.22" in inference.specifier
