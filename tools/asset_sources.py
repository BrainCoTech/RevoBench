"""Verify the packaged scene files against the pinned selection."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/revobench"
CATALOG = ROOT / "configs/assets"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check():
    catalog = json.loads((CATALOG / "source_catalog.json").read_text())
    pin = CATALOG / catalog["selection"]
    if digest(pin) != catalog["selection_sha256"]:
        raise SystemExit("The asset selection has changed.")
    files = json.loads(pin.read_text())
    actual = {
        path.relative_to(ASSETS).as_posix(): digest(path)
        for folder in ("scenes", "models", "textures", "notices", "policies")
        for path in (ASSETS / folder).rglob("*")
        if path.is_file()
    }
    changed = sorted(
        k for k in files.keys() | actual.keys() if files.get(k) != actual.get(k)
    )
    if changed:
        raise SystemExit(
            "Missing, modified or unexpected assets\n" + "\n".join(changed)
        )
    print(f"Verified {len(files)} files.")


def check_usd():
    from pxr import UsdUtils

    builtins = {"OmniPBR.mdl", "OmniGlass.mdl", "OmniPBR_Opacity.mdl", "OmniSurface.mdl", "gltf/pbr.mdl"}
    layers = [
        path
        for folder in ("scenes", "models")
        for path in (ASSETS / folder).rglob("*")
        if path.suffix in {".usd", ".usda", ".usdc"}
    ]
    for layer in layers:
        for group in UsdUtils.ExtractExternalReferences(str(layer)):
            for ref in group:
                if ref in builtins:
                    continue
                target = (layer.parent / ref).resolve()
                if Path(ref).is_absolute() or not target.is_relative_to(ASSETS) or not target.is_file():
                    raise SystemExit(f"{layer.name}: invalid asset path {ref}")
    print(f"Verified references in {len(layers)} USD layers.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["check"])
    parser.add_argument("--usd", action="store_true", help="Check USD paths with usd-core")
    args = parser.parse_args()
    check()
    if args.usd:
        check_usd()
