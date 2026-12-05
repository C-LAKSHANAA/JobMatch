import argparse
import csv
import sys
from collections import Counter
from pathlib import Path


REQUIRED_COLUMNS = {
    "query_id",
    "query",
    "job_id",
    "title",
    "company",
    "location",
    "snippet",
    "relevance",
}


def validate(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("Judgments CSV has no header row")
        missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")

        counts: Counter[int] = Counter()
        seen: set[tuple[int, int]] = set()
        row_count = 0
        for line_number, row in enumerate(reader, start=2):
            try:
                query_id = int(row["query_id"])
                job_id = int(row["job_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Line {line_number}: invalid query_id or job_id") from exc
            if (query_id, job_id) in seen:
                raise ValueError(f"Line {line_number}: duplicate query_id/job_id")
            seen.add((query_id, job_id))

            label = (row.get("relevance") or "").strip()
            if not label:
                raise ValueError(f"Line {line_number}: blank relevance")
            try:
                relevance = int(label)
            except ValueError as exc:
                raise ValueError(f"Line {line_number}: relevance must be 0, 1, or 2") from exc
            if relevance not in (0, 1, 2):
                raise ValueError(f"Line {line_number}: relevance must be 0, 1, or 2")
            counts[query_id] += 1
            row_count += 1

    return {"rows": row_count, "queries": len(counts), "counts": dict(sorted(counts.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an evaluation judgments CSV.")
    parser.add_argument("path", nargs="?", type=Path, default=Path("eval/judgments.csv"))
    args = parser.parse_args()
    try:
        report = validate(args.path)
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}", file=sys.stderr)
        return 2
    print(f"Valid judgments: {report['rows']} rows across {report['queries']} queries")
    print("Rows per query:")
    for query_id, count in report["counts"].items():
        print(f"  {query_id}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
