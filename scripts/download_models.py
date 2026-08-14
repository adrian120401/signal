from __future__ import annotations

import hashlib
import json
import urllib.request

from app.paths import bundled_root, writable_model_dir


def sha256(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    manifest_path = bundled_root() / "models" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    destination = writable_model_dir()
    for filename, model in manifest["models"].items():
        target = destination / filename
        if target.exists() and (not model.get("sha256") or sha256(target) == model["sha256"]):
            print(f"OK {filename}")
            continue
        print(f"Descargando {filename}…")
        partial = target.with_suffix(target.suffix + ".part")
        urllib.request.urlretrieve(model["url"], partial)
        actual = sha256(partial)
        expected = model.get("sha256")
        if expected and actual != expected:
            partial.unlink(missing_ok=True)
            raise RuntimeError(f"SHA-256 inválido para {filename}: {actual}")
        partial.replace(target)
        print(f"Guardado {target} sha256={actual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
