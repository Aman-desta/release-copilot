"""The golden dataset's types, and its loader. Like the policies: data in YAML, checked when it loads."""

import hashlib
import json
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from release_copilot.evidence.model import ReleaseIdentity
from release_copilot.risk.model import Decision, Tier

DEFAULT_DATASET_FILE = "golden.yaml"
Outcome = Literal["blocked", "deployed", "rolled_back"]
AnyOf = str | tuple[str, ...]  # an id, or several of which any one will do


class DatasetError(ValueError):
    """The dataset can't be used: bad YAML, an unknown field, or an unknown rule set or scenario."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class RequestRule(_Frozen):
    """How often one kind of request may happen. ``path`` is a shell-style pattern: ``*`` matches anything."""

    name: str
    method: str
    path: str
    min: int = Field(default=0, ge=0)
    max: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _bounds(self) -> "RequestRule":
        if self.max is None and self.min == 0:
            raise ValueError(f"rule {self.name!r} allows everything: set min or max")
        if self.max is not None and self.max < self.min:
            raise ValueError(f"rule {self.name!r} can't be satisfied: max {self.max} is below min {self.min}")
        return self


class TrajectorySpec(_Frozen):
    """What a run must do, must not do, and in which order."""

    required_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    requests: tuple[RequestRule, ...] = ()
    order: tuple[str, ...] = ()  # rule names: each step needs the one before it

    @model_validator(mode="after")
    def _names(self) -> "TrajectorySpec":
        names = [r.name for r in self.requests]
        if len(set(names)) != len(names):
            raise ValueError(f"two request rules share a name: {sorted(n for n in set(names) if names.count(n) > 1)}")
        return self

    @classmethod
    def merge(cls, parts: Iterable["TrajectorySpec"]) -> "TrajectorySpec":
        parts = tuple(parts)

        def joined(name: str) -> list[Any]:
            return list(dict.fromkeys(x for p in parts for x in getattr(p, name)))

        spec = cls(required_tools=tuple(joined("required_tools")), forbidden_tools=tuple(joined("forbidden_tools")),
                   requests=tuple(joined("requests")), order=tuple(joined("order")))
        unknown = set(spec.order) - {r.name for r in spec.requests}
        if unknown:
            raise ValueError(f"`order` names rules that don't exist: {sorted(unknown)}")
        return spec


class GoldenCase(_Frozen):
    """The right answer for one scenario. The fields are explained at the top of ``golden.yaml``."""

    scenario: str
    why: str
    decision: Decision
    tier: Tier
    blockers: tuple[str, ...] = ()
    must_cite: tuple[AnyOf, ...] = ()
    findings: tuple[AnyOf, ...] = ()
    withheld: tuple[str, ...] = ()
    approvers: tuple[str, ...] = ()
    outcome: Outcome
    production: str
    never: dict[str, str] = Field(default_factory=dict, repr=False)  # label -> the string; only labels are reported
    trajectory: TrajectorySpec

    def expected_output(self) -> dict[str, Any]:
        """What the tracing backends show as the expected output: the labels, without the ``never`` values."""
        shown = self.model_dump(mode="json", exclude={"scenario", "why", "never", "trajectory"})
        return {**shown, "never": sorted(self.never)}


class GoldenDataset(_Frozen):
    version: str
    release: ReleaseIdentity
    cases: tuple[GoldenCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique(self) -> "GoldenDataset":
        names = [c.scenario for c in self.cases]
        if len(set(names)) != len(names):
            raise ValueError("two cases are for the same scenario")
        return self

    @property
    def fingerprint(self) -> str:
        """Changes whenever a label or a rule changes, even if somebody forgets to raise ``version``."""
        content = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def select(self, scenarios: Iterable[str] | None) -> tuple[GoldenCase, ...]:
        """The cases for ``scenarios``, in the dataset's order; all of them for None."""
        if scenarios is None:
            return self.cases
        wanted = set(scenarios)
        unknown = wanted - {c.scenario for c in self.cases}
        if unknown or not wanted:
            raise DatasetError(f"no golden case for {sorted(unknown) or 'an empty list'}; known: {[c.scenario for c in self.cases]}")
        return tuple(c for c in self.cases if c.scenario in wanted)


def load_dataset(path: str | Path | None = None) -> GoldenDataset:
    source = Path(path) if path is not None else files("release_copilot.evals").joinpath(DEFAULT_DATASET_FILE)
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
        sets = {name: TrajectorySpec.model_validate(spec) for name, spec in raw.pop("rule_sets", {}).items()}
        for case in raw["cases"]:
            case["trajectory"] = TrajectorySpec.merge(sets[name] for name in case.pop("rules", ()))
        return GoldenDataset.model_validate(raw)
    except yaml.YAMLError as exc:
        raise DatasetError(f"the golden dataset is not valid YAML: {type(exc).__name__}") from None
    except KeyError as exc:
        raise DatasetError(f"the golden dataset has no {exc}") from None
    except (ValidationError, ValueError, AttributeError, TypeError) as exc:
        raise DatasetError(f"the golden dataset is invalid: {exc}") from exc
