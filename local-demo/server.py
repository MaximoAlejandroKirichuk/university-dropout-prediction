"""Serve the two frozen model estimates on localhost; never train here."""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
ROUTE = re.compile(r"/api/predictions/(first-semester|two-semesters)/(profile-[ab]|sim-(?:0|[1-9][0-9]?)(?:-(?:0|[1-9][0-9]?)){3})")


def estimate(model, fields):
    z = model["intercept"] + math.fsum(
        weight * (fields[name] - mean) / scale
        for name, mean, scale, weight in zip(
            model["features"], model["mean"], model["scale"], model["coefficients"], strict=True
        )
    )
    # Evaluate the logistic sigmoid without overflowing on a very negative logit.
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1 + exp_z)


def create_server(port=8765):
    artifact = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    if artifact["format"] != 1 or artifact["positive_class"] != "Dropout":
        raise ValueError("The model artifact format or positive class is unsupported.")
    models = artifact["models"]
    full_order = models["two-semesters"]["features"]
    profiles = {
        row["id"]: dict(zip(full_order, row["values"], strict=True))
        for row in json.loads((ROOT / "examples.json").read_text(encoding="utf-8"))
    }

    simulation = json.loads((ROOT / "simulation.json").read_text(encoding="utf-8"))

    def example_fields(example):
        if not example.startswith("sim-"):
            return profiles.get(example)
        values = map(int, example.split("-")[1:])
        fields = profiles[simulation["base"]].copy()
        for spec, value in zip(simulation["fields"], values, strict=True):
            if value not in spec["choices"]:
                return None
            fields[spec["key"]] = value
        return fields

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            if status == 405:
                self.send_header("Allow", "GET")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self):
            if "?" in self.path or self.headers.get("Content-Length", "0") != "0" or (
                "Transfer-Encoding" in self.headers
            ):
                self.reply(400, {"error": "Only a fictional example ID in the path is accepted."})
                return
            match = ROUTE.fullmatch(self.path)
            if match is None:
                self.reply(404, {"error": "Unknown model or fictional example."})
                return
            model, example = match.groups()
            fields = example_fields(example)
            if fields is None:
                self.reply(404, {"error": "Unknown fictional example."})
                return
            self.reply(200, {
                "example_id": example,
                "model": model,
                "dropout_estimate": estimate(models[model], fields),
            })

        def method_not_allowed(self):
            self.reply(405, {"error": "Use GET with a fictional example ID."})

        do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = method_not_allowed

        def log_message(self, fmt, *args):
            # Do not keep request paths, bodies, or visitor data.
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    try:
        server = create_server(args.port)
    except FileNotFoundError as error:
        parser.exit(1, f"Demo artifact missing: {error.filename}. See README.md.\n")
    with server:
        print(f"Python inference listening on http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
