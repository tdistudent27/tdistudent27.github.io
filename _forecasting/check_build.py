"""Check the real Pages artifact, including payload integrity and private-file exclusion."""

from pathlib import Path
import sys

from engine import validate_bundle


def check_build(destination):
    destination = Path(destination)
    snapshot = validate_bundle(destination / "assets/treasury-lab/data")
    for relative in ("treasury-lab/index.html", "assets/treasury-lab/lab.mjs",
                     "assets/treasury-lab/logic.mjs", "assets/treasury-lab/lab.css",
                     "assets/treasury-lab/echarts.min.js", "projects/index.html"):
        if not (destination / relative).is_file():
            raise ValueError(f"Missing deployed application file: {relative}")
    if 'id="treasury-lab"' not in (destination / "treasury-lab/index.html").read_text():
        raise ValueError("Application page did not render")
    for private in ("_forecasting", "_research", ".github", ".git"):
        if (destination / private).exists():
            raise ValueError(f"Private build tooling exposed: {private}")
    print(f"Pages artifact validated; forecast origin {snapshot['meta']['origin']}")


if __name__ == "__main__":
    check_build(sys.argv[1] if len(sys.argv) > 1 else "_site")
