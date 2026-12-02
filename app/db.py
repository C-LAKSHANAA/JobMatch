import psycopg


def check_database(database_url: str) -> None:
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        connection.execute("SELECT 1")
