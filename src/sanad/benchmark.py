"""Build controlled case bundles. This module alone uses simulator truth."""

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from sanad.config import ROOT, load_faults, load_island, load_yaml
from sanad.island.exercise import run_exercise
from sanad.public import Case, Passage, PublicBundle, Query
from sanad.schema import EventKind

MANIFEST = ROOT / "data" / "benchmark" / "cases.yaml"
BENCHMARK_VERSION = "sanad-evidence-v1"
Split = Literal["dev", "test"]
Wording = Literal["operational", "paraphrase"]
CONDITIONS = {
    "inventory": "F1-inventory",
    "approval": "F2-approval-delay",
    "routing": "F3-wrong-authority",
}
SCENARIOS = {
    "desk_recap": ("dev", 1.0, 0, 0),
    "shift_brief": ("dev", 1.08, 0, 1),
    "field_notebook": ("test", 1.16, 1, -1),
    "radio_digest": ("test", 1.24, 2, 0),
    "dispatch_thread": ("test", 1.12, 1, 1),
    "handover_card": ("test", 1.28, 0, -1),
}


class CaseSpec(BaseModel):
    seed: int
    scenario: str
    condition: Literal["inventory", "approval", "routing"]
    operational: str
    paraphrase: str
    evidence: str
    distractor: str
    matched: bool = False


class Judgment(BaseModel):
    query_id: str
    case_id: str
    incident: str
    wording: Wording
    scenario: str
    condition: str
    injected: bool
    activated: bool
    sufficient: list[str] = Field(default_factory=list)


class GoldBundle(BaseModel):
    version: str
    split: Split
    public_digest: str
    judgments: list[Judgment]


def _id(key: str) -> str:
    return sha256(f"{BENCHMARK_VERSION}/{key}".encode()).hexdigest()[:16]


def _island_for(scenario: str, base: dict) -> dict:
    _, rain_scale, shift, stock_change = SCENARIOS[scenario]
    island = deepcopy(base)
    island["rainfall_mm"] = {
        town: [0] * shift + [round(amount * rain_scale, 2) for amount in rain[: len(rain) - shift]]
        for town, rain in base["rainfall_mm"].items()
    }
    for asset in island["resources"]:
        if asset["id"] in {"pump", "boat"}:
            asset["stock"] += stock_change
    return island


def build_benchmark(out: Path, manifest: Path = MANIFEST) -> dict[str, int]:
    specs = [CaseSpec.model_validate(raw) for raw in load_yaml(manifest)["cases"]]
    if len({spec.seed for spec in specs}) != len(specs):
        raise ValueError("A simulator seed can appear in only one base incident")
    world, catalogue = load_island(), load_faults()
    cases: dict[str, list[Case]] = defaultdict(list)
    queries: dict[str, list[Query]] = defaultdict(list)
    labels: dict[str, list[Judgment]] = defaultdict(list)
    for i, spec in enumerate(specs):
        split = SCENARIOS[spec.scenario][0]
        fault = CONDITIONS[spec.condition]
        record = run_exercise(_island_for(spec.scenario, world), catalogue, [fault], spec.seed)
        affected = [
            e
            for e in record.events
            if e.kind == EventKind.DISPATCH and fault in record.truth.event_faults.get(e.id, ())
        ]
        if not affected:
            raise ValueError(f"Manifest case {i + 1} has no affected dispatch")
        target = affected[spec.seed % len(affected)]
        reference = str(target.data["household"])
        incident = _id(f"incident/{i}")
        # The original target dispatch can contain sufficient evidence for inventory. Use the
        # same replacement policy in every mechanism and matched variant.
        background = sorted(
            (e for e in record.events if e.id != target.id),
            key=lambda e: (reference not in e.text, abs(e.time - target.time), e.id),
        )[:24]
        other = next(
            str(e.data["household"])
            for e in background
            if "household" in e.data and e.data["household"] != reference
        )
        # Serialize only text and new IDs. E.g. actor, paths and simulator fields cannot enter.
        passages = [
            Passage(passage_id=_id(f"{incident}/record/{j}"), text=e.text)
            for j, e in enumerate(background)
        ]
        passages.append(
            Passage(
                passage_id=_id(f"{incident}/distractor"),
                text=spec.distractor.format(ref=reference, other=other),
            )
        )
        if spec.condition != "inventory":
            passages.append(Passage(passage_id=_id(f"{incident}/eta"), text=target.text))
        evidence = Passage(
            passage_id=_id(f"{incident}/trace"), text=spec.evidence.format(ref=reference)
        )
        for has_evidence in (True, False) if spec.matched else (True,):
            case_id = _id(f"{incident}/{int(has_evidence)}")
            texts = [*passages, evidence] if has_evidence else passages
            cases[split].append(
                Case(case_id=case_id, passages=sorted(texts, key=lambda p: p.passage_id))
            )
            for wording in ("operational", "paraphrase"):
                query_id = _id(f"{case_id}/{wording}")
                text = getattr(spec, wording).format(ref=reference)
                queries[split].append(Query(query_id=query_id, case_id=case_id, text=text))
                labels[split].append(
                    Judgment(
                        query_id=query_id,
                        case_id=case_id,
                        incident=incident,
                        wording=wording,
                        scenario=spec.scenario,
                        condition=spec.condition,
                        injected=True,
                        activated=True,
                        sufficient=[evidence.passage_id] if has_evidence else [],
                    )
                )
    for split in ("dev", "test"):
        public = PublicBundle(cases=cases[split], queries=queries[split])
        gold = GoldBundle(
            version=BENCHMARK_VERSION,
            split=split,
            public_digest=public.digest(),
            judgments=labels[split],
        )
        folder = out / split
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "public.json").write_text(
            public.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        (folder / "gold.json").write_text(gold.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return {split: len(items) for split, items in cases.items()}
