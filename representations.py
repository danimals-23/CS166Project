"""Named molecular representations, each built from SMILES in the candidate table.

Every representation is a function from the candidate DataFrame to a sparse matrix.
Registering them by name is what makes the central research question testable: the
training script holds the model fixed and varies only which blocks are stacked.

Fingerprints are computed once per unique SMILES and then indexed back out to rows,
which matters because a few hundred precursors are shared across tens of thousands
of candidate rows.
"""
from __future__ import annotations

import logging
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys
from rdkit.Chem import rdFingerprintGenerator as rfg

from .cleavage import BOND_FEATURE_NAMES, bond_features, find_cleavage

RDLogger.DisableLog("rdApp.*")

try:
    from rdkit.Avalon import pyAvalonTools as _avalon
except ImportError:  # optional in some RDKit builds
    _avalon = None

PRECURSOR_SMILES = "precursor_smiles"
FRAGMENT_SMILES = "fragment_smiles"

# Columns that are consequences of peak matching. Using any of them as a feature
# would leak the label, so they are blocked by substring match.
LEAKAGE_TOKENS = (
    "matched", "mass_error", "provisional_label", "training_eligible",
    "ambiguous", "match_candidate_count", "peak_mz", "intensity", "split",
)

ELECTRONIC_COLUMNS = [
    f"{side}_charge_{stat}"
    for side in ("precursor", "fragment")
    for stat in ("mean", "std", "min", "max", "abs_sum", "positive_sum", "negative_sum")
]
STRUCTURAL_COLUMNS = [
    f"{side}_{prop}"
    for side in ("precursor", "fragment")
    for prop in ("exact_mass", "heavy_atoms", "formal_charge", "hbd", "hba",
                 "tpsa", "rings", "rotatable_bonds")
] + ["cleavage_count", "candidate_charge", "candidate_mz"]
# ppm_tolerance is deliberately absent: it is constant across the dataset and
# contributes nothing but a zero-variance column.


# --------------------------------------------------------------------------- #
# fingerprint back-ends
# --------------------------------------------------------------------------- #

def _morgan(n_bits: int, radius: int, features: bool = False, counts: bool = False):
    kwargs = {"radius": radius, "fpSize": n_bits}
    if features:
        kwargs["atomInvariantsGenerator"] = rfg.GetMorganFeatureAtomInvGen()
    gen = rfg.GetMorganGenerator(**kwargs)
    call = gen.GetCountFingerprintAsNumPy if counts else gen.GetFingerprintAsNumPy
    return lambda mol: call(mol)


def _rdkit_fp(n_bits: int):
    gen = rfg.GetRDKitFPGenerator(fpSize=n_bits)
    return lambda mol: gen.GetFingerprintAsNumPy(mol)


def _atom_pair(n_bits: int):
    gen = rfg.GetAtomPairGenerator(fpSize=n_bits)
    return lambda mol: gen.GetFingerprintAsNumPy(mol)


def _torsion(n_bits: int):
    gen = rfg.GetTopologicalTorsionGenerator(fpSize=n_bits)
    return lambda mol: gen.GetFingerprintAsNumPy(mol)


def _maccs(mol):
    return np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)


def _avalon_fp(n_bits: int):
    if _avalon is None:
        raise RuntimeError("Avalon fingerprints unavailable in this RDKit build")
    return lambda mol: np.array(_avalon.GetAvalonFP(mol, nBits=n_bits), dtype=np.float32)


# name -> (callable, width)
BACKENDS: Dict[str, Tuple[Callable, int]] = {
    "morgan1024r2": (_morgan(1024, 2), 1024),
    "morgan2048r2": (_morgan(2048, 2), 2048),
    "morgan2048r3": (_morgan(2048, 3), 2048),
    "fcfp2048r2": (_morgan(2048, 2, features=True), 2048),
    "morgancount1024r2": (_morgan(1024, 2, counts=True), 1024),
    "maccs": (_maccs, 167),
    "rdkit2048": (_rdkit_fp(2048), 2048),
    "atompair2048": (_atom_pair(2048), 2048),
    "torsion2048": (_torsion(2048), 2048),
}
if _avalon is not None:
    BACKENDS["avalon1024"] = (_avalon_fp(1024), 1024)


def _encode_unique(smiles: Sequence[str], backend: str) -> sparse.csr_matrix:
    """Fingerprint each row, computing once per distinct SMILES string."""
    fn, width = BACKENDS[backend]
    series = pd.Series(smiles, dtype="object")
    uniques, inverse = np.unique(series.fillna("").to_numpy().astype(str), return_inverse=True)

    rows, cols, vals = [], [], []
    for i, smi in enumerate(uniques):
        if not smi:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        arr = np.asarray(fn(mol), dtype=np.float32)
        nz = np.flatnonzero(arr)
        rows.extend([i] * nz.size)
        cols.extend(nz.tolist())
        vals.extend(arr[nz].tolist())

    table = sparse.csr_matrix(
        (np.asarray(vals, dtype=np.float32), (rows, cols)),
        shape=(len(uniques), width), dtype=np.float32,
    )
    return table[inverse]


# --------------------------------------------------------------------------- #
# block builders
# --------------------------------------------------------------------------- #

def _pair_block(df: pd.DataFrame, backend: str) -> Tuple[sparse.csr_matrix, List[str]]:
    """Precursor fingerprint concatenated with fragment fingerprint."""
    width = BACKENDS[backend][1]
    prec = _encode_unique(df[PRECURSOR_SMILES].to_numpy(), backend)
    frag = _encode_unique(df[FRAGMENT_SMILES].to_numpy(), backend)
    names = ([f"{backend}_prec_{i}" for i in range(width)]
             + [f"{backend}_frag_{i}" for i in range(width)])
    return sparse.hstack([prec, frag], format="csr", dtype=np.float32), names


def _neutral_loss_block(df: pd.DataFrame, backend: str) -> Tuple[sparse.csr_matrix, List[str]]:
    """Bits in the precursor but not the fragment: a description of what was lost.

    Fragment and neutral loss are chemically different objects, and the standard
    concatenation of precursor and fragment fingerprints never states the difference
    explicitly.
    """
    width = BACKENDS[backend][1]
    prec = (_encode_unique(df[PRECURSOR_SMILES].to_numpy(), backend) > 0).astype(np.float32)
    frag = (_encode_unique(df[FRAGMENT_SMILES].to_numpy(), backend) > 0).astype(np.float32)
    loss = prec - prec.multiply(frag)          # set difference on the bit vectors
    loss.eliminate_zeros()
    return loss.tocsr(), [f"loss_{backend}_{i}" for i in range(width)]


def _bond_env_block(df: pd.DataFrame, radius: int, n_bits: int = 1024):
    """Circular fingerprint rooted at the atoms of the cleaved bond.

    This is the representation the related work predicts should matter most, and the
    one the previous feature sets omitted entirely.
    """
    gen = rfg.GetMorganGenerator(radius=radius, fpSize=n_bits)
    pairs = list(zip(df[PRECURSOR_SMILES].to_numpy(), df[FRAGMENT_SMILES].to_numpy()))
    unique_pairs = {}
    for p in pairs:
        unique_pairs.setdefault(p, len(unique_pairs))

    rows, cols, found = [], [], 0
    for (prec_smi, frag_smi), i in unique_pairs.items():
        cl = find_cleavage(str(prec_smi), str(frag_smi))
        if cl is None or not cl.atom_indices:
            continue
        mol = Chem.MolFromSmiles(str(prec_smi))
        if mol is None:
            continue
        arr = gen.GetFingerprintAsNumPy(mol, fromAtoms=list(cl.atom_indices))
        nz = np.flatnonzero(arr)
        rows.extend([i] * nz.size)
        cols.extend(nz.tolist())
        found += 1

    table = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, cols)),
        shape=(len(unique_pairs), n_bits), dtype=np.float32,
    )
    index = np.fromiter((unique_pairs[p] for p in pairs), dtype=np.int64, count=len(pairs))
    logging.info("bond_env_r%d: cleavage located for %d/%d unique pairs (%.1f%%)",
                 radius, found, len(unique_pairs), 100.0 * found / max(len(unique_pairs), 1))
    return table[index], [f"bondenv_r{radius}_{i}" for i in range(n_bits)]


def _bond_feat_block(df: pd.DataFrame) -> Tuple[sparse.csr_matrix, List[str]]:
    """Dense, human-readable properties of the cleaved bond."""
    pairs = list(zip(df[PRECURSOR_SMILES].to_numpy(), df[FRAGMENT_SMILES].to_numpy()))
    cache: Dict[Tuple[str, str], List[float]] = {}
    out = np.zeros((len(pairs), len(BOND_FEATURE_NAMES)), dtype=np.float32)
    for row, pair in enumerate(pairs):
        key = (str(pair[0]), str(pair[1]))
        if key not in cache:
            cache[key] = bond_features(*key)
        out[row] = cache[key]
    return sparse.csr_matrix(out), list(BOND_FEATURE_NAMES)


def _numeric_block(df: pd.DataFrame, columns: Sequence[str]) -> Tuple[sparse.csr_matrix, List[str]]:
    """Precomputed numeric columns, median-imputed. Scaling happens at train time."""
    usable = [c for c in columns
              if c in df.columns and not any(t in c for t in LEAKAGE_TOKENS)]
    if not usable:
        raise ValueError("no usable numeric columns found")
    values = df[usable].apply(pd.to_numeric, errors="coerce")
    values = values.fillna(values.median(axis=0)).fillna(0.0)
    return sparse.csr_matrix(values.to_numpy(dtype=np.float32)), usable


# --------------------------------------------------------------------------- #
# registry
# --------------------------------------------------------------------------- #

BLOCKS: Dict[str, Callable[[pd.DataFrame], Tuple[sparse.csr_matrix, List[str]]]] = {
    **{name: (lambda df, b=name: _pair_block(df, b)) for name in BACKENDS},
    "neutralloss1024r2": lambda df: _neutral_loss_block(df, "morgan1024r2"),
    "bondenv_r1": lambda df: _bond_env_block(df, 1),
    "bondenv_r2": lambda df: _bond_env_block(df, 2),
    "bondfeat": _bond_feat_block,
    "descriptors": lambda df: _numeric_block(df, ELECTRONIC_COLUMNS + STRUCTURAL_COLUMNS),
    # Ablation: the same descriptors without candidate m/z, which cannot leak the
    # label but could let the model learn where library peaks happen to be dense.
    "descriptors_nomz": lambda df: _numeric_block(
        df, [c for c in ELECTRONIC_COLUMNS + STRUCTURAL_COLUMNS if c != "candidate_mz"]),
}

# Blocks whose columns are continuous and must be standardized before a linear model.
DENSE_BLOCKS = {"descriptors", "descriptors_nomz", "bondfeat", "morgancount1024r2"}


def build_block(name: str, df: pd.DataFrame):
    if name not in BLOCKS:
        raise KeyError(f"unknown block {name!r}; available: {sorted(BLOCKS)}")
    return BLOCKS[name](df)
