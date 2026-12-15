#!/usr/bin/env python3
"""Stage 1: build and cache molecular representations.

Featurization is slow (RDKit) and training is fast, so they are separated. Each
representation is cached once as a sparse matrix and reused by every model that
includes it, which is what makes sweeping many representations practical.

Example:
    python featurize.py --data-dir massbank_output --features-dir features
    python featurize.py --blocks morgan1024r2 bondenv_r2 descriptors
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import List

from scipy import sparse

from fragpipe.data import TARGET, load_candidates, table_digest
from fragpipe.representations import BLOCKS, DENSE_BLOCKS

DEFAULT_BLOCKS = [
    # fingerprint families: the comparison the research question is about
    "morgan1024r2", "morgan2048r2", "morgan2048r3", "fcfp2048r2",
    "morgancount1024r2", "maccs", "rdkit2048", "atompair2048", "torsion2048",
    "avalon1024",
    # representations of the break itself
    "neutralloss1024r2", "bondenv_r1", "bondenv_r2", "bondfeat",
    # precomputed numeric features
    "descriptors", "descriptors_nomz",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build and cache representation blocks")
    p.add_argument("--data-dir", type=Path, default=Path("massbank_output"))
    p.add_argument("--features-dir", type=Path, default=Path("features"))
    p.add_argument("--blocks", nargs="+", default=None,
                   help=f"subset to build (default: all). Available: {sorted(BLOCKS)}")
    p.add_argument("--force", action="store_true", help="rebuild blocks already cached")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()





def main() -> int:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)s %(message)s")
    args.features_dir.mkdir(parents=True, exist_ok=True)

    df = load_candidates(args.data_dir)
    digest = table_digest(df)
    logging.info("%d candidate rows, %d positives (%.2f%%), %d spectra, digest %s",
                 len(df), int(df[TARGET].sum()), 100.0 * df[TARGET].mean(),
                 df["spectrum_id"].nunique(), digest)

    requested: List[str] = args.blocks or DEFAULT_BLOCKS
    unknown = [b for b in requested if b not in BLOCKS]
    if unknown:
        raise SystemExit(f"unknown blocks {unknown}; available: {sorted(BLOCKS)}")

    manifest_path = args.features_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get("digest") not in (None, digest):
        logging.warning("candidate table changed since last run; rebuilding all blocks")
        manifest = {}
    manifest.setdefault("digest", digest)
    manifest.setdefault("n_rows", len(df))
    manifest.setdefault("blocks", {})

    for name in requested:
        path = args.features_dir / f"{name}.npz"
        if path.exists() and not args.force and name in manifest["blocks"]:
            logging.info("%-20s cached (%d columns)", name, manifest["blocks"][name]["n_columns"])
            continue
        start = time.time()
        try:
            matrix, columns = BLOCKS[name](df)
        except Exception as exc:                      # one bad block must not sink the run
            logging.error("%-20s FAILED: %s", name, exc)
            continue
        sparse.save_npz(path, matrix.tocsr())
        manifest["blocks"][name] = {
            "n_columns": int(matrix.shape[1]),
            "nnz": int(matrix.nnz),
            "density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
            "dense": name in DENSE_BLOCKS,
            "columns": columns if len(columns) <= 64 else columns[:64] + ["..."],
            "seconds": round(time.time() - start, 1),
        }
        logging.info("%-20s built: %d columns, %.2f%% dense, %.1fs",
                     name, matrix.shape[1], 100 * manifest["blocks"][name]["density"],
                     manifest["blocks"][name]["seconds"])

    manifest_path.write_text(json.dumps(manifest, indent=2))
    logging.info("wrote %s (%d blocks cached)", manifest_path, len(manifest["blocks"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
