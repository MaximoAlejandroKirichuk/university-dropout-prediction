"""Rebuild the static fictional-profile comparison from the frozen models."""

import json
from pathlib import Path

from server import estimate

ROOT = Path(__file__).resolve().parent
MODEL_IDS = ("first-semester", "two-semesters")
PROFILE_IDS = ("profile-a", "profile-b")


def main():
    artifact = json.loads((ROOT / "models.json").read_bytes())
    if artifact["format"] != 1 or artifact["positive_class"] != "Dropout":
        raise ValueError("Unsupported model artifact format or positive class.")
    models = {key: artifact["models"][key] for key in MODEL_IDS}
    features = {key: model["features"] for key, model in models.items()}
    examples = json.loads((ROOT / "examples.json").read_bytes())
    if tuple(row["id"] for row in examples) != PROFILE_IDS:
        raise ValueError("The static comparison expects the two notebook examples in order.")

    profiles = {}
    for row in examples:
        fields = dict(zip(features["two-semesters"], row["values"], strict=True))
        profiles[row["id"]] = {
            "inputs": fields,
            "estimates": {key: estimate(model, fields) for key, model in models.items()},
        }

    payload = {"positiveClass": artifact["positive_class"], "features": features, "profiles": profiles}
    (ROOT / "src/data/profile-estimates.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
