import csv
from pathlib import Path

from scripts.generate_update_batch import generate_update_batch
from scripts.ingest import (
    calculate_content_hash,
    host_accessible_database_url,
    parse_epoch_milliseconds,
    parse_posted_at,
    parse_remote,
    record_from_csv,
)
from scripts.sample_dataset import make_sample


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def make_posting(
    job_id: str,
    title: str,
    description: str,
    company: str = "Example Co",
) -> dict[str, str]:
    return {
        "job_id": job_id,
        "company_name": company,
        "title": title,
        "description": description,
        "remote_allowed": "",
        "formatted_work_type": "",
        "formatted_experience_level": "",
        "original_listed_time": "",
        "listed_time": "",
        "skills_desc": "",
        "job_posting_url": "",
        "application_url": "",
    }


def test_sampling_filters_deduplicates_and_keeps_reproducible_strata(tmp_path: Path) -> None:
    columns = list(make_posting("1", "Software Engineer", "x" * 220))
    description = "A sufficiently long role description " * 8
    rows = [
        make_posting("1", "Software Engineer", description),
        make_posting("2", "Software Developer", description + " distinct"),
        make_posting("3", "Office Coordinator", description + " unrelated"),
        make_posting("4", "Office Assistant", description + " another unrelated"),
        make_posting("5", "Analyst", "Too short"),
        make_posting("1", "Software Engineer", description + " duplicate id"),
    ]
    input_path = tmp_path / "source.csv"
    output_path = tmp_path / "sample.csv"
    write_csv(input_path, columns, rows)

    result = make_sample(input_path, output_path, seed=42, per_group=1)

    sampled = read_csv(output_path)
    assert result["rows_read"] == 6
    assert result["eligible_tech_titles"] == 2
    assert result["eligible_other_titles"] == 2
    assert result["selected_tech_titles"] == 1
    assert result["selected_random_distractors"] == 1
    assert len(sampled) == 2
    assert len({row["job_id"] for row in sampled}) == 2
    again_result = make_sample(input_path, tmp_path / "again.csv", seed=42, per_group=1)
    assert {key: value for key, value in again_result.items() if key != "output"} == {
        key: value for key, value in result.items() if key != "output"
    }
    assert read_csv(tmp_path / "again.csv") == sampled


def test_remote_parser_preserves_unknown_as_null() -> None:
    assert parse_remote("1") is True
    assert parse_remote("1.0") is True
    assert parse_remote("YES") is True
    assert parse_remote("0") is False
    assert parse_remote("0.0") is False
    assert parse_remote("no") is False
    assert parse_remote("") is None
    assert parse_remote("unknown") is None


def test_timestamp_parser_handles_scientific_notation_and_invalid_fallback() -> None:
    timestamp = parse_epoch_milliseconds("1.713397508e+12")
    assert timestamp is not None
    assert timestamp.isoformat() == "2024-04-17T23:45:08+00:00"
    assert parse_posted_at("invalid", "1713397508000").isoformat() == timestamp.isoformat()
    assert parse_epoch_milliseconds("not-a-time") is None
    assert parse_epoch_milliseconds("") is None


def test_record_combines_requirements_and_hashes_normalized_fields() -> None:
    row = make_posting(
        " 42 ",
        "  Data   Analyst ",
        "  A useful description. ",
        "  Example   Company  ",
    )
    row["skills_desc"] = "SQL and reporting"
    row["remote_allowed"] = "mystery"
    record = record_from_csv(row)

    assert record is not None
    assert record.external_id == "42"
    assert record.company_name == "Example Company"
    assert record.is_remote is None
    assert record.skills == ()
    assert "Skills and requirements:\nSQL and reporting" in record.description
    assert record.content_hash == calculate_content_hash(
        record.title,
        record.company_name,
        record.description,
    )


def test_compose_database_hostname_is_rewritten_for_host_ingestion() -> None:
    assert host_accessible_database_url(
        "postgresql://user:pass@db:5432/jobmatch"
    ) == "postgresql://user:pass@localhost:5432/jobmatch"
    assert host_accessible_database_url(
        "postgresql://user:pass@localhost:5432/jobmatch"
    ) == "postgresql://user:pass@localhost:5432/jobmatch"


def test_update_batch_is_seeded_and_has_requested_change_counts(tmp_path: Path) -> None:
    columns = list(make_posting("1", "Data Engineer", "Description " * 40))
    source_rows = [
        make_posting(str(i), f"Data Engineer {i}", f"Description {i} " * 40)
        for i in range(1, 21)
    ]
    input_path = tmp_path / "sample.csv"
    output_path = tmp_path / "update.csv"
    write_csv(input_path, columns, source_rows)

    summary = generate_update_batch(
        input_path,
        output_path,
        seed=42,
        change_fraction=0.1,
        remove_count=2,
        add_count=2,
    )

    updated = read_csv(output_path)
    assert summary["changed_rows"] == 2
    assert summary["removed_rows"] == 2
    assert summary["added_rows"] == 2
    assert summary["output_rows"] == 20
    assert sum("[Simulated description update" in row["description"] for row in updated) == 2
    assert sum("[simulated addition]" in row["title"] for row in updated) == 2
