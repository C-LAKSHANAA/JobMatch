import argparse
import csv
import json
import random
import sys
from pathlib import Path


SEED = 42
CHANGE_FRACTION = 0.05
REMOVE_COUNT = 10
ADD_COUNT = 10
CHANGE_MARKER = "[Simulated description update for incremental-ingestion testing.]"
ADD_MARKER = "[Simulated new posting for incremental-ingestion testing.]"


def read_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    csv.field_size_limit(min(sys.maxsize, 2_147_483_647))
    with path.open("r", encoding="utf-8-sig", newline="", errors="replace") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "job_id" not in reader.fieldnames:
            raise ValueError("Input CSV must have a header including job_id")
        rows = [{key: value or "" for key, value in row.items() if key is not None} for row in reader]
        return reader.fieldnames, rows


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def generate_update_batch(
    input_path: Path,
    output_path: Path,
    *,
    seed: int = SEED,
    change_fraction: float = CHANGE_FRACTION,
    remove_count: int = REMOVE_COUNT,
    add_count: int = ADD_COUNT,
) -> dict[str, int | float | str]:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")
    if not 0 <= change_fraction <= 1:
        raise ValueError("change_fraction must be between 0 and 1")
    if remove_count < 0 or add_count < 0:
        raise ValueError("remove_count and add_count cannot be negative")

    fieldnames, rows = read_rows(input_path)
    if not rows:
        raise ValueError("Input sample is empty")
    if len({row.get("job_id", "") for row in rows}) != len(rows):
        raise ValueError("Input sample contains duplicate job_id values")
    if remove_count >= len(rows):
        raise ValueError("remove_count must leave at least one source row")

    rng = random.Random(seed)
    changed_count = round(len(rows) * change_fraction)
    changed_indices = set(rng.sample(range(len(rows)), changed_count))
    available_indices = [i for i in range(len(rows)) if i not in changed_indices]
    removed_indices = set(rng.sample(available_indices, min(remove_count, len(available_indices))))
    kept = [dict(row) for i, row in enumerate(rows) if i not in removed_indices]
    kept_by_id = {row["job_id"]: row for row in kept}

    for index in changed_indices:
        if index in removed_indices:
            continue
        row = kept_by_id[rows[index]["job_id"]]
        existing_description = row.get("description", "").rstrip()
        row["description"] = f"{existing_description}\n\n{CHANGE_MARKER}"

    kept_ids = {row["job_id"] for row in rows}
    additions: list[dict[str, str]] = []
    for index in range(add_count):
        row = dict(rng.choice(kept))
        base_job_id = f"simulated-{seed}-{index + 1:04d}"
        job_id = base_job_id
        suffix = 1
        while job_id in kept_ids:
            job_id = f"{base_job_id}-{suffix}"
            suffix += 1
        kept_ids.add(job_id)
        row["job_id"] = job_id
        row["title"] = f"{row.get('title', '').strip()} [simulated addition]"
        row["description"] = f"{row.get('description', '').rstrip()}\n\n{ADD_MARKER}"
        if "job_posting_url" in row:
            row["job_posting_url"] = ""
        if "application_url" in row:
            row["application_url"] = ""
        if "original_listed_time" in row:
            row["original_listed_time"] = ""
        if "listed_time" in row:
            row["listed_time"] = ""
        additions.append(row)

    result = kept + additions
    rng.shuffle(result)
    write_rows(output_path, fieldnames, result)
    actual_changed = sum(
        1
        for index in changed_indices
        if index not in removed_indices
    )
    return {
        "input": str(input_path),
        "output": str(output_path),
        "seed": seed,
        "input_rows": len(rows),
        "changed_fraction": change_fraction,
        "changed_rows": actual_changed,
        "removed_rows": len(removed_indices),
        "added_rows": len(additions),
        "output_rows": len(result),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate changed, removed, and added postings for incremental-ingest testing."
    )
    parser.add_argument("input", type=Path, help="Path to the sampled CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/samples/job_postings_update.csv"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--change-fraction", type=float, default=CHANGE_FRACTION)
    parser.add_argument("--remove-count", type=int, default=REMOVE_COUNT)
    parser.add_argument("--add-count", type=int, default=ADD_COUNT)
    args = parser.parse_args()
    result = generate_update_batch(
        args.input,
        args.output,
        seed=args.seed,
        change_fraction=args.change_fraction,
        remove_count=args.remove_count,
        add_count=args.add_count,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
