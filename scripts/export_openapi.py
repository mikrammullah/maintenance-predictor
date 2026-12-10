"""Write the API's OpenAPI spec to docs/openapi.json (hand this file to the UI builder)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mpredict.api import app  # noqa: E402

(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "openapi.json").write_text(json.dumps(app.openapi(), indent=2) + "\n")
print("wrote docs/openapi.json")
