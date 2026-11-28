"""Generate a validated, atomic static research snapshot; never fabricate data."""

import argparse
from pathlib import Path

import pandas as pd

from engine import build_snapshot, publish_bundle, retrieve_daily, utc_now, validate_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("assets/treasury-lab/data"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.validate_only:
        snapshot = validate_bundle(args.output)
    else:
        as_of = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        raw = retrieve_daily(as_of)
        retrieved_at = utc_now()
        snapshot = build_snapshot(raw, as_of, retrieved_at)
        publish_bundle(snapshot, args.output)
    print(f"Validated all configurations: origin {snapshot['meta']['origin']}; "
          f"{snapshot['meta']['estimation_n']} monthly observations.")


if __name__ == "__main__":
    main()
