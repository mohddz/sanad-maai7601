"""Validate the fresh synthetic audit's complete public time-window export."""

import argparse
import json
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path

from sanad.public import PublicBundle


def validate_collection(folder: Path) -> dict:
    public_path = folder / "public.json"
    public = PublicBundle.model_validate_json(public_path.read_bytes())
    source = json.loads((folder / "source-logs.json").read_text())
    metadata = json.loads((folder / "collection-metadata.json").read_text())
    cases = {case.case_id: case for case in public.cases}
    sources = {incident["case_id"]: incident for incident in source["incidents"]}
    queries = {query.query_id: query for query in public.queries}
    if len(sources) != len(source["incidents"]) or set(sources) != set(cases):
        raise ValueError("Source incidents must match public cases once each")
    total_source = excluded = 0
    seen_queries = set()
    seen_cases = set()
    for incident in metadata["incidents"]:
        cid = incident["case_id"]
        if cid in seen_cases or cid not in cases:
            raise ValueError("Metadata cases must match public cases once each")
        seen_cases.add(cid)
        anchor = datetime.fromisoformat(incident["anchor"]["timestamp"])
        start = datetime.fromisoformat(incident["window"]["start_inclusive"])
        end = datetime.fromisoformat(incident["window"]["end_inclusive"])
        if start != anchor - timedelta(hours=2) or end != anchor + timedelta(hours=2):
            raise ValueError("Windows must be inclusive two hours around the public anchor")
        records = sources[cid]["records"]
        if any(
            len({row[key] for row in records}) != len(records)
            for key in ("source_sequence", "record_id")
        ):
            raise ValueError("Duplicate source sequence or record ID")
        if not any(
            row["record_id"] == incident["anchor"]["record_id"]
            and row["timestamp"] == incident["anchor"]["timestamp"]
            for row in records
        ):
            raise ValueError("Public anchor must resolve to a source record")
        window = sorted(
            (row for row in records if start <= datetime.fromisoformat(row["timestamp"]) <= end),
            key=lambda row: (datetime.fromisoformat(row["timestamp"]), row["source_sequence"]),
        )
        actual = [(passage.passage_id, passage.text) for passage in cases[cid].passages]
        expected = [
            (row["record_id"], f"{row['timestamp']} | {row['actor']}: {row['prose']}")
            for row in window
        ]
        if actual != expected:
            raise ValueError(f"Public case {cid} is not the exact full source window")
        if incident["window"]["included_record_ids"] != [row["record_id"] for row in window]:
            raise ValueError("Declared window IDs do not match source extraction")
        for variant in incident["query_variants"]:
            qid = variant["query_id"]
            if qid in seen_queries or qid not in queries:
                raise ValueError("Query variants must map every public query once")
            seen_queries.add(qid)
            if queries[qid].case_id != cid or queries[qid].text != variant["text"]:
                raise ValueError("Variant query does not match public text and case")
        total_source += len(records)
        excluded += len(records) - len(window)
    if seen_queries != set(queries) or seen_cases != set(cases):
        raise ValueError("Collection metadata is incomplete")
    return {
        "status": (
            "Structural validation only; not label validation or proof of authoring chronology"
        ),
        "public_sha256": sha256(public_path.read_bytes()).hexdigest(),
        "public_digest": public.digest(),
        "cases": len(cases),
        "queries": len(queries),
        "source_records": total_source,
        "public_records": sum(len(case.passages) for case in public.cases),
        "time_excluded_records": excluded,
        "all_windows_exactly_match": True,
        "every_query_variant_matches": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(validate_collection(args.folder), indent=2) + "\n")


if __name__ == "__main__":
    main()
