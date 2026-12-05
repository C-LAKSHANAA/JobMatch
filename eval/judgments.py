import csv
from pathlib import Path


JUDGING_COLUMNS = (
    "query_id",
    "query",
    "job_id",
    "title",
    "company",
    "location",
    "snippet",
    "relevance",
)


def load_judgments(
    path: Path,
    *,
    valid_query_ids: set[int] | None = None,
) -> dict[int, dict[int, int]]:
    judgments: dict[int, dict[int, int]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            raise ValueError("Judgments CSV has no header row")
        missing = set(JUDGING_COLUMNS).difference(reader.fieldnames)
        if missing:
            raise ValueError(
                f"Judgments CSV is missing columns: {', '.join(sorted(missing))}"
            )

        for line_number, row in enumerate(reader, start=2):
            try:
                query_id = int(row["query_id"])
                job_id = int(row["job_id"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Judgments CSV line {line_number} has invalid query_id or job_id"
                ) from exc
            if query_id < 1 or job_id < 1:
                raise ValueError(f"Judgments CSV line {line_number} has a non-positive id")
            if valid_query_ids is not None and query_id not in valid_query_ids:
                raise ValueError(
                    f"Judgments CSV line {line_number} references unknown query_id {query_id}"
                )

            relevance_text = (row.get("relevance") or "").strip()
            if not relevance_text:
                raise ValueError(
                    f"Judgments CSV line {line_number} has a blank relevance label"
                )
            try:
                relevance = int(relevance_text)
            except ValueError as exc:
                raise ValueError(
                    f"Judgments CSV line {line_number} has invalid relevance"
                ) from exc
            if relevance not in (0, 1, 2):
                raise ValueError(
                    f"Judgments CSV line {line_number} relevance must be 0, 1, or 2"
                )

            query_judgments = judgments.setdefault(query_id, {})
            if job_id in query_judgments:
                raise ValueError(
                    f"Judgments CSV has duplicate query_id/job_id on line {line_number}"
                )
            query_judgments[job_id] = relevance
    return judgments
