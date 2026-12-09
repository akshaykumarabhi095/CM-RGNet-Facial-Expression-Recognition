"""Package cleaned dataset and source code from @NEW into Kaggle-ready zip archives."""

import argparse
import zipfile
from pathlib import Path


def _zip_paths(root: Path, include_rel_paths: list[str], out_zip: Path, compression: int = zipfile.ZIP_DEFLATED) -> int:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=compression) as zf:
        for rel in include_rel_paths:
            p = root / rel
            if not p.exists():
                print(f"  [SKIP missing] {p}")
                continue
            if p.is_file():
                zf.write(p, arcname=rel)
                count += 1
            else:
                for f in sorted(p.rglob("*")):
                    if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                        zf.write(f, arcname=f.relative_to(root).as_posix())
                        count += 1
                        if count % 5000 == 0:
                            print(f"  ... {out_zip.name}: {count} files added", flush=True)
    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Created {out_zip.name}: {count} files ({size_mb:.1f} MB)", flush=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Package @NEW code and dataset for Kaggle")
    parser.add_argument("--code-only", action="store_true", help="Only rebuild cm_rgnet_code.zip")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_dir = root / "kaggle_upload"

    # 1. Code bundle (includes notebooks/)
    _zip_paths(
        root,
        ["configs", "data", "losses", "models", "training", "evaluation", "tests", "scripts", "notebooks"],
        out_dir / "cm_rgnet_code.zip",
    )

    if args.code_only:
        return

    # 2. Preprocessed dataset bundle (ZIP_STORED avoids recompressing JPEGs for ~5x faster packaging)
    _zip_paths(
        root,
        [
            "raf_db/train_aligned",
            "raf_db/test_aligned",
            "raf_db/landmarks",
            "raf_db/dataset_split.json",
            "raf_db/train_labels.csv",
            "raf_db/test_labels.csv",
        ],
        out_dir / "rafdb_v2_dataset.zip",
        compression=zipfile.ZIP_STORED,
    )


if __name__ == "__main__":
    main()
