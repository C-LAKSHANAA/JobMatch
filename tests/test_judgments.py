import csv

import pytest

from eval.judgments import JUDGING_COLUMNS, load_judgments


def write_judgments(path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=JUDGING_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def judgment_row(**overrides):
    row = {
        "query_id": "1",
        "query": "python developer",
        "job_id": "17",
        "title": "Python developer",
        "company": "Example Co",
        "snippet": "Build software",
        "relevance": "2",
    }
    return {**row, **overrides}


def test_loads_complete_labels_and_checks_query_ids(tmp_path) -> None:
    path = tmp_path / "judgments.csv"
    write_judgments(path, [judgment_row()])

    assert load_judgments(path, valid_query_ids={1}) == {1: {17: 2}}


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (judgment_row(relevance=""), "blank relevance"),
        (judgment_row(relevance="3"), "must be 0, 1, or 2"),
        (judgment_row(query_id="8"), "unknown query_id"),
    ],
)
def test_rejects_invalid_labels_and_unknown_queries(tmp_path, row, error) -> None:
    path = tmp_path / "judgments.csv"
    write_judgments(path, [row])

    with pytest.raises(ValueError, match=error):
        load_judgments(path, valid_query_ids={1})


def test_rejects_duplicate_query_job_pairs(tmp_path) -> None:
    path = tmp_path / "judgments.csv"
    write_judgments(path, [judgment_row(), judgment_row()])

    with pytest.raises(ValueError, match="duplicate query_id/job_id"):
        load_judgments(path)
