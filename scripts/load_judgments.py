import argparse
import csv
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

from app.config import get_database_url
from eval.judgments import load_judgments
from scripts.ingest import host_accessible_database_url


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load eval/judgments.csv into the eval_judgments table."
    )
    parser.add_argument("path", nargs="?", type=Path, default=Path("eval/judgments.csv"))
    args = parser.parse_args()
    load_dotenv(".env")
    database_url = host_accessible_database_url(get_database_url())
    judgments = load_judgments(args.path)
    queries: dict[int, str] = {}
    with args.path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        for row in reader:
            query_id = int(row["query_id"])
            queries[query_id] = row["query"].strip()

    with psycopg.connect(database_url, connect_timeout=3) as connection:
        with connection.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO eval_queries (id, query)
                VALUES (%s, %s)
                ON CONFLICT (id) DO UPDATE SET query = EXCLUDED.query
                """,
                [(query_id, query) for query_id, query in queries.items()],
            )
            cursor.execute("DELETE FROM eval_judgments")
            cursor.executemany(
                """
                INSERT INTO eval_judgments (query_id, job_id, relevance)
                VALUES (%s, %s, %s)
                """,
                [
                    (query_id, job_id, relevance)
                    for query_id, query_values in judgments.items()
                    for job_id, relevance in query_values.items()
                ],
            )
    print(f"Loaded {sum(len(v) for v in judgments.values())} judgments")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
