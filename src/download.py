"""Download and verify the four public Dawn Chorus files used by the project."""
import argparse
import hashlib
from pathlib import Path
import subprocess

BASE = "https://zenodo.org/records/10895837/files"
FILES = {
    "acoustic_annotations.tsv": "ce2ec49cedf38c8cec63f613f28ff948",
    "acoustic_files.tsv": "a86ade9b105d897b3389fa7ae1df23d3",
    "annotation_metadata.tsv": "a476060d06c3682c6d7fa68696f7245f",
    "annotated_recordings.zip": "e74ff21f756f0f5deca64133fcc0e021",
}


def valid(path, checksum):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest() == checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = args.data / name
        part = path.with_suffix(path.suffix + ".part")
        if not valid(path, checksum):
            if not valid(part, checksum):
                subprocess.run(["curl", "--fail", "--location", "--retry", "4", "--continue-at", "-",
                                "--output", str(part), f"{BASE}/{name}"], check=True)
            if not valid(part, checksum):
                raise RuntimeError(f"Checksum mismatch. Move {part} aside and retry.")
            part.replace(path)
        print(f"Verified {path}")


if __name__ == "__main__":
    main()
