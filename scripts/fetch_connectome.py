from __future__ import annotations

import sys
from pathlib import Path

import httpx

FILES = {
    "neuron_annotations.tsv": "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/"
                              "supplemental_files/Supplemental_file1_neuron_annotations.tsv",
    "proofread_connections_783.feather": "https://zenodo.org/records/10676866/files/"
                                         "proofread_connections_783.feather?download=1",
}


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{dest.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> None:
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/connectome")
    target.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = target / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"{name}: already present")
            continue
        download(url, dest)


if __name__ == "__main__":
    main()
