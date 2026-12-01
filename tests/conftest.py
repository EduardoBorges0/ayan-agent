import pytest


@pytest.fixture(autouse=True)
def private_database(monkeypatch, tmp_path):
    """Nenhum teste lê ou escreve a base de dados real do utilizador (conversas, memórias)."""
    monkeypatch.setattr("config.connections.sqlite_connection.AYAN_DB_PATH", tmp_path / "ayan-test.db")
