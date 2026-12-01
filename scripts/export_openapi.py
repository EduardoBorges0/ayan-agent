import json
from pathlib import Path

from app_router import app

OPENAPI_PATH = Path(__file__).resolve().parent.parent / "docs" / "openapi.json"


def render() -> str:
    return json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n"


if __name__ == "__main__":
    OPENAPI_PATH.write_text(render(), encoding="utf-8", newline="\n")
    print(f"OpenAPI exportado para {OPENAPI_PATH}")
