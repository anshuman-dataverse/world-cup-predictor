"""Persisted user profile. Stores favorite_team, detail_level, output_format."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Literal

from worldcup.config import USER_PROFILE_PATH

DetailLevel = Literal["brief", "balanced", "deep"]
OutputFormat = Literal["prose", "bullets"]


@dataclass
class UserProfile:
    favorite_team: str | None = None
    detail_level: DetailLevel = "balanced"
    output_format: OutputFormat = "prose"
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        bits = []
        if self.favorite_team:
            bits.append(f"favorite team: {self.favorite_team}")
        bits.append(f"detail level: {self.detail_level}")
        bits.append(f"output format: {self.output_format}")
        if self.notes:
            bits.append(f"notes: {'; '.join(self.notes)}")
        return ", ".join(bits)


def load_profile() -> UserProfile:
    if USER_PROFILE_PATH.exists():
        data = json.loads(USER_PROFILE_PATH.read_text())
        return UserProfile(**data)
    return UserProfile()


def save_profile(profile: UserProfile) -> None:
    USER_PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    USER_PROFILE_PATH.write_text(json.dumps(profile.to_dict(), indent=2))


__all__ = ["UserProfile", "load_profile", "save_profile"]
