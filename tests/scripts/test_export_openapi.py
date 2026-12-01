from scripts.export_openapi import OPENAPI_PATH, render


def test_committed_openapi_matches_the_app():
    assert OPENAPI_PATH.read_text(encoding="utf-8") == render(), (
        "docs/openapi.json está desatualizado: corra python -m scripts.export_openapi"
    )
