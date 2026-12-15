"""Recover which bond was cleaved, given a precursor and one of its fragments.

The dataset records precursor_smiles and fragment_smiles but not the bond that was
broken to produce the fragment. The local chemistry around that bond is what governs
cleavage (Nowatzky et al. 2025), so recovering it is a prerequisite for any
bond-environment feature.

Method: substructure-match the fragment onto the precursor. Bonds with exactly one
endpoint inside the matched atom set are the cleaved bonds, and those endpoints are
the atoms whose neighbourhood we describe.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Tuple

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

# Match strategies, tried in order. Fragment ions can carry charges or differ in
# implicit hydrogen count from the parent substructure, so exact matching is tried
# first and progressively relaxed.
_EXACT, _LOOSE, _GENERIC = "exact", "loose", "generic"
MATCH_MODES = (_EXACT, _LOOSE, _GENERIC)


@dataclass(frozen=True)
class Cleavage:
    """Where a fragment detached from its precursor."""

    atom_indices: Tuple[int, ...]   # precursor atoms on the cleaved bonds
    bond_indices: Tuple[int, ...]   # precursor bonds that were broken
    n_matches: int                  # distinct placements of the fragment (1 = unambiguous)
    mode: str                       # which match strategy succeeded

    @property
    def n_bonds(self) -> int:
        return len(self.bond_indices)


def _query(frag: Chem.Mol, mode: str) -> Chem.Mol:
    if mode == _EXACT:
        return frag
    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.adjustDegree = False
    params.adjustHeavyDegree = False
    if mode == _GENERIC:
        params.makeBondsGeneric = True
    return Chem.AdjustQueryProperties(Chem.Mol(frag), params)


def _crossing_bonds(prec: Chem.Mol, matched: frozenset) -> List[int]:
    return [
        b.GetIdx()
        for b in prec.GetBonds()
        if (b.GetBeginAtomIdx() in matched) != (b.GetEndAtomIdx() in matched)
    ]


@lru_cache(maxsize=200_000)
def find_cleavage(precursor_smiles: str, fragment_smiles: str) -> Optional[Cleavage]:
    """Locate the bond(s) broken to produce `fragment_smiles` from `precursor_smiles`.

    Returns None when the fragment cannot be placed on the precursor, which happens
    for rearranged fragments and for parse failures. Callers treat None as "no bond
    information available" and fall back to a zero feature vector.
    """
    if not precursor_smiles or not fragment_smiles:
        return None
    prec = Chem.MolFromSmiles(precursor_smiles)
    frag = Chem.MolFromSmiles(fragment_smiles)
    if prec is None or frag is None:
        return None

    for mode in MATCH_MODES:
        try:
            matches = prec.GetSubstructMatches(_query(frag, mode), uniquify=True, maxMatches=50)
        except Exception:
            continue
        if not matches:
            continue
        # Several placements are possible on symmetric molecules. Prefer the one
        # implying the fewest broken bonds, which is the most parsimonious cleavage.
        best_bonds = None
        for match in matches:
            bonds = _crossing_bonds(prec, frozenset(match))
            if best_bonds is None or len(bonds) < len(best_bonds):
                best_bonds = bonds
        if best_bonds is None:
            continue
        atoms = sorted(
            {idx for b in best_bonds
             for idx in (prec.GetBondWithIdx(b).GetBeginAtomIdx(),
                         prec.GetBondWithIdx(b).GetEndAtomIdx())}
        )
        return Cleavage(tuple(atoms), tuple(sorted(best_bonds)), len(matches), mode)
    return None


# Elements given their own indicator in the engineered bond features. Anything else
# falls into the trailing "other" slot.
_ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")

BOND_FEATURE_NAMES = (
    ["bond_found", "n_cleaved_bonds", "n_placements", "match_loose", "match_generic"]
    + ["frac_bond_in_ring", "frac_atom_in_ring", "frac_atom_aromatic"]
    + ["mean_atom_degree", "max_atom_degree", "mean_atom_hs", "mean_formal_charge"]
    + [f"elem_{e}" for e in _ELEMENTS] + ["elem_other"]
    + ["frac_heteroatom", "mean_ring_size_min"]
)


def bond_features(precursor_smiles: str, fragment_smiles: str) -> List[float]:
    """Dense, interpretable description of the cleaved bond(s).

    Complements the bond-environment fingerprint: the fingerprint says *which*
    substructure surrounds the break, these say what kind of bond it was. Returns a
    zero vector (with bond_found = 0) when the cleavage cannot be located.
    """
    n = len(BOND_FEATURE_NAMES)
    cl = find_cleavage(precursor_smiles, fragment_smiles)
    if cl is None or not cl.bond_indices:
        return [0.0] * n

    prec = Chem.MolFromSmiles(precursor_smiles)
    if prec is None:
        return [0.0] * n

    bonds = [prec.GetBondWithIdx(i) for i in cl.bond_indices]
    atoms = [prec.GetAtomWithIdx(i) for i in cl.atom_indices]
    ring = prec.GetRingInfo()

    elem_counts = {e: 0.0 for e in _ELEMENTS}
    other = 0.0
    for a in atoms:
        sym = a.GetSymbol()
        if sym in elem_counts:
            elem_counts[sym] += 1.0
        else:
            other += 1.0

    def mean(vals):
        return float(sum(vals) / len(vals)) if vals else 0.0

    min_ring = []
    for a in atoms:
        sizes = [s for s in range(3, 9) if ring.IsAtomInRingOfSize(a.GetIdx(), s)]
        min_ring.append(min(sizes) if sizes else 0)

    return [
        1.0,
        float(len(bonds)),
        float(cl.n_matches),
        1.0 if cl.mode == _LOOSE else 0.0,
        1.0 if cl.mode == _GENERIC else 0.0,
        mean([1.0 if b.IsInRing() else 0.0 for b in bonds]),
        mean([1.0 if a.IsInRing() else 0.0 for a in atoms]),
        mean([1.0 if a.GetIsAromatic() else 0.0 for a in atoms]),
        mean([a.GetDegree() for a in atoms]),
        float(max((a.GetDegree() for a in atoms), default=0)),
        mean([a.GetTotalNumHs() for a in atoms]),
        mean([a.GetFormalCharge() for a in atoms]),
        *[elem_counts[e] for e in _ELEMENTS],
        other,
        mean([0.0 if a.GetSymbol() == "C" else 1.0 for a in atoms]),
        mean(min_ring),
    ]
