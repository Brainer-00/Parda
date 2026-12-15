"""Resolve supported disclosure actions without storing personal values."""
from dataclasses import dataclass
import json
from pathlib import Path

from .redaction import Region

SUPPORTED = frozenset({"face", "cnic", "phone", "email", "name", "student_id", "address"})


@dataclass(frozen=True)
class Policy:
    profile: str
    retain: frozenset[str]

    def __post_init__(self):
        if self.profile not in {"public", "custom"}:
            raise ValueError("Only public and custom are available in this prototype")
        if not self.retain <= SUPPORTED:
            raise ValueError("Unsupported retention category")
        if self.profile == "public" and self.retain:
            raise ValueError("Public policy does not permit overrides")

    def selected(self, regions: list[Region]) -> list[Region]:
        if any(r.category not in SUPPORTED for r in regions):
            raise ValueError("Unexpected detection category")
        return [r for r in regions if r.category not in self.retain]


def load_policy(profile: str, retain: list[str], confirmed: bool,
                path: Path = Path("config/policies.json")) -> Policy:
    """Read the proposed policy document, enforcing only implemented categories."""
    if profile not in {"public", "custom"}:
        raise ValueError("Unsupported profile; whole-card detection is not implemented")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["schema_version"] != 1:
        raise ValueError("Unsupported policy schema")
    base = config["profiles"][profile]
    if base["mask_style"] != "opaque":
        raise ValueError("Unsupported masking style")
    actions = {category: base["actions"][category] for category in SUPPORTED}
    if any(action not in {"conceal", "retain"} for action in actions.values()):
        raise ValueError("Invalid category action")
    requested = frozenset(retain)
    if not requested <= SUPPORTED:
        raise ValueError("Unsupported retention category")
    retained = frozenset(k for k, v in actions.items() if v == "retain") | requested
    if retained and not confirmed:
        raise ValueError("Explicit confirmation is required to retain sensitive categories")
    return Policy(profile, retained)
