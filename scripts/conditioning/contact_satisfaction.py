#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Stanford University and Howard Hughes Medical Institute. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fraction of an input's contact pairs that a structure satisfies, measured the way the model was trained.

Each side of a pair is a token: a nucleotide is its C1', a protein residue its CA, a ligand side the named atom
(contacts on a ligand are atom-wise). A pair with weight > 0 is satisfied below the training threshold for its
pair type (nucleotide-nucleotide 12 A, nucleotide-ligand 10 A, any protein side 12 A, ligand-ligand 4 A); a pair
with weight < 0 (far apart) is satisfied above --far-threshold (training 60 A); a pair with weight 0 is ambiguous
to the model and is reported apart, not scored. A polymer side that names an atom other than its
token's centre atom, or a ligand side with no atom, is reported unmapped: the model drops such pairs too.

Structures are mapped onto the input's chain letters by sequence (ligands by CCD code), so a ground-truth CIF in
author numbering and a prediction in construct numbering are read the same way.

Usage:
  python contact_satisfaction.py --input-json arm_input.json STRUCT [STRUCT ...] [--out sat.tsv] [--per-pair pp.tsv]
The pairs are the input's conditioning.contact_pairs; --pairs-json takes them from another input JSON.

The structure, chain-lettering and reference-mapping helpers here are shared by the other scripts in this directory.
"""

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

POLYMER_KEYS = {"rnaSequence": "rna", "dnaSequence": "dna", "proteinChain": "protein"}
NUC = ("rna", "dna")
THRESH = {"nuc": 12.0, "ligand": 10.0, "protein": 12.0, "intraligand": 4.0}
CENTRE = {"rna": "C1'", "dna": "C1'", "protein": "CA"}


# ----------------------------------------------------------------------------- input chains
@dataclass
class QChain:
    letter: str
    kind: str  # rna | dna | protein | ligand | ion
    seq: str = ""  # polymer sequence
    ccd: list = field(default_factory=list)  # ligand CCD codes, one residue each


def chain_letter(asym):
    return chr(ord("A") + asym) if asym < 26 else f"chain_{asym}"


def load_entry(path, name=None):
    data = json.loads(Path(path).read_text())
    entries = data if isinstance(data, list) else [data]
    if name is not None:
        entries = [e for e in entries if e.get("name") == name]
    if len(entries) != 1:
        sys.exit(f"{path}: expected one entry{' named ' + name if name else ''}, found {len(entries)}; use --name")
    return data, entries[0]


def query_chains(entry):
    """Physical chains in listing order (count copies, ligands and ions included), lettered as the pipeline does."""
    out, asym = [], 0
    for s in entry.get("sequences", []):
        key = next((k for k in list(POLYMER_KEYS) + ["ligand", "ion"] if k in s), None)
        if key is None:
            sys.exit(f"unknown entity in input: {sorted(s)}")
        v = s[key]
        for _ in range(int(v.get("count", 1) or 1)):
            if key in POLYMER_KEYS:
                q = QChain(chain_letter(asym), POLYMER_KEYS[key], seq=v["sequence"].upper())
            elif key == "ligand":
                lig = str(v["ligand"])
                q = QChain(chain_letter(asym), "ligand", ccd=lig[4:].split("_") if lig.startswith("CCD_") else [])
            else:
                q = QChain(chain_letter(asym), "ion", ccd=[str(v["ion"]).upper()])
            out.append(q)
            asym += 1
    return out


def parse_spec(spec, qchains):
    """'A:10-14,A:20,B' -> set of (chain, res); a bare chain letter means all of its residues."""
    by = {q.letter: q for q in qchains}
    out = set()
    for tok in filter(None, (t.strip() for t in spec.split(","))):
        m = re.fullmatch(r"([A-Za-z0-9_]+)(?::(-?\d+)(?:-(-?\d+))?)?", tok)
        if not m or m.group(1) not in by:
            sys.exit(f"bad residue spec {tok!r} (chains: {sorted(by)})")
        q = by[m.group(1)]
        n = len(q.seq) if q.seq else max(1, len(q.ccd))
        lo, hi = (1, n) if m.group(2) is None else (int(m.group(2)), int(m.group(3) or m.group(2)))
        if lo < 1 or hi > n or lo > hi:
            sys.exit(f"residue spec {tok!r} outside chain {q.letter} (1-{n})")
        out.update((q.letter, r) for r in range(lo, hi + 1))
    return out


# ----------------------------------------------------------------------------- structures
@dataclass
class Res:
    chain: str
    num: int
    name: str
    polymer: bool
    atoms: dict  # atom name -> np.array(3)
    one: str = "X"  # one-letter code (polymer)
    elements: dict = field(default_factory=dict)  # atom name -> element symbol


def load_residues(path):
    """Heavy atoms of model 1, waters dropped, first altloc kept; residue number = label_seq when present.

    A residue is a polymer residue when its entity is a polymer of known type, or it is a tabulated nucleotide or
    amino acid; anything else (a ligand, an ion) is not."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_hydrogens()
    # Nucleo prediction CIFs type every entity 'polymer', ligands included (with an unknown polymer type)
    known_poly = {
        sub
        for e in st.entities
        if e.entity_type == gemmi.EntityType.Polymer and e.polymer_type != gemmi.PolymerType.Unknown
        for sub in e.subchains
    }
    out = []
    for ch in st[0]:
        for r in ch:
            if r.is_water():
                continue
            atoms, elements = {}, {}
            for a in r:
                if a.altloc not in ("\0", "A") or a.name in atoms:
                    continue
                atoms[a.name] = np.array(a.pos.tolist())
                elements[a.name] = a.element.name
            info = gemmi.find_tabulated_residue(r.name)
            polymer = r.entity_type == gemmi.EntityType.Polymer and (
                r.subchain in known_poly or bool(info and (info.is_nucleic_acid() or info.is_amino_acid()))
            )
            one = "X"
            if polymer:
                one = info.one_letter_code.upper() if info and info.one_letter_code.strip() else "X"
                if one == "X" and info and info.fasta_code():
                    one = info.fasta_code()
            num = r.label_seq if (polymer and r.label_seq is not None) else r.seqid.num
            out.append(Res(ch.name, int(num), r.name, polymer, atoms, one, elements))
    return out


def _aligner():
    from Bio.Align import PairwiseAligner

    a = PairwiseAligner()
    a.mode = "global"
    a.match_score, a.mismatch_score = 2, -1.5
    a.open_gap_score, a.extend_gap_score = -8, -0.4
    for side in ("left", "right"):
        for who in ("query", "target"):
            setattr(a, f"{who}_{side}_open_gap_score", -1)
            setattr(a, f"{who}_{side}_extend_gap_score", -0.1)
    return a


def map_to_query(residues, qchains, chain_map=None):
    """{(ref_chain, ref_num): (q_letter, q_res)} plus a per-chain report.

    Polymer chains: each query chain takes the unused reference polymer chain of the same type that aligns best
    (ties go to the chain with the query's letter); chain_map {query_letter: ref_chain} forces a pick. Ligands and
    ions: the first unused reference residue with the CCD code."""
    chain_map = chain_map or {}
    ref_chains = {}
    for r in residues:
        if r.polymer:
            ref_chains.setdefault(r.chain, []).append(r)
    for c in ref_chains:
        ref_chains[c].sort(key=lambda r: r.num)
    aligner = _aligner()
    used, mapping, report = set(), {}, []
    for q in qchains:
        if q.kind not in POLYMER_KEYS.values():
            continue
        cands = [chain_map[q.letter]] if q.letter in chain_map else [c for c in ref_chains if c not in used]
        best = None
        for c in cands:
            if c not in ref_chains:
                sys.exit(f"--chain-map: reference has no polymer chain {c!r} (has {sorted(ref_chains)})")
            rseq = (
                "".join(r.one for r in ref_chains[c]).replace("T", "U")
                if q.kind == "rna"
                else "".join(r.one for r in ref_chains[c])
            )
            qseq = q.seq.replace("T", "U") if q.kind == "rna" else q.seq
            aln = aligner.align(qseq, rseq)[0]
            score = (aln.score, c == q.letter)
            if best is None or score > best[0]:
                best = (score, c, aln)
        if best is None:
            report.append(f"{q.letter}: no reference chain left")
            continue
        _, c, aln = best
        used.add(c)
        n_al = n_id = 0
        for (qs, qe), (ts, te) in zip(*aln.aligned):
            for k in range(qe - qs):
                rr = ref_chains[c][ts + k]
                mapping[(c, rr.num)] = (q.letter, int(qs + k + 1))
                n_al += 1
                n_id += rr.one == q.seq[qs + k] or (rr.one == "T" and q.seq[qs + k] == "U")
        report.append(f"{q.letter} <- ref {c}: {n_al}/{len(q.seq)} aligned, {n_id} identical")
    used_lig = set()
    for q in qchains:
        if q.kind not in ("ligand", "ion"):
            continue
        for k, code in enumerate(q.ccd):
            hit = next(
                (r for r in residues if not r.polymer and r.name == code and (r.chain, r.num) not in used_lig), None
            )
            if hit is None:
                report.append(f"{q.letter}: no reference residue {code}")
                continue
            used_lig.add((hit.chain, hit.num))
            mapping[(hit.chain, hit.num)] = (q.letter, k + 1)
            report.append(f"{q.letter} <- ref {hit.chain}:{hit.name}{hit.num}")
    return mapping, report


def query_view(residues, qchains, chain_map=None):
    """{(q_letter, q_res): Res} for every reference residue that maps onto the query."""
    mapping, report = map_to_query(residues, qchains, chain_map)
    return {mapping[(r.chain, r.num)]: r for r in residues if (r.chain, r.num) in mapping}, report


# ----------------------------------------------------------------------------- pairs
def normalise_pairs(pairs):
    """Contact pairs as dicts: a bare [i, j] pair becomes chain A to chain A at weight 1."""
    out = []
    for p in pairs:
        if isinstance(p, (list, tuple)):
            out.append(dict(chain_i="A", res_i=int(p[0]), chain_j="A", res_j=int(p[1]), weight=1.0))
        else:
            out.append(
                dict(
                    chain_i=p["chain_i"],
                    res_i=int(p["res_i"]),
                    atom_i=p.get("atom_i"),
                    chain_j=p["chain_j"],
                    res_j=int(p["res_j"]),
                    atom_j=p.get("atom_j"),
                    weight=float(p.get("weight", 1.0)),
                )
            )
    return out


def pair_threshold(kind_i, kind_j):
    """The training contact threshold in A for a pair of token kinds (nucleotide, protein, ligand or ion)."""
    lig_i, lig_j = kind_i in ("ligand", "ion"), kind_j in ("ligand", "ion")
    if lig_i and lig_j:
        return THRESH["intraligand"]
    if (lig_i and kind_j in NUC) or (lig_j and kind_i in NUC):
        return THRESH["ligand"]
    if "protein" in (kind_i, kind_j):
        return THRESH["protein"]
    return THRESH["nuc"]


def side_coord(view, kinds, chain, res, atom):
    """(xyz, problem) for one side of a pair."""
    kind = kinds.get(chain)
    if kind is None:
        return None, f"no chain {chain}"
    r = view.get((chain, res))
    if kind in ("ligand", "ion"):
        if not atom:
            return None, "ligand side without atom name"
        if r is None or atom not in r.atoms:
            return None, f"{chain}:{res}.{atom} absent"
        return r.atoms[atom], None
    if atom and atom != CENTRE[kind]:
        return None, f"{chain}:{res}.{atom} is not the token centre atom {CENTRE[kind]}"
    if r is None or CENTRE[kind] not in r.atoms:
        return None, f"{chain}:{res} absent"
    return r.atoms[CENTRE[kind]], None


def satisfaction(view, qchains, pairs, far_threshold):
    """One row per pair: distance, threshold and whether the structure satisfies it, or the reason it was not
    scored (unmapped side, weight 0).
    """
    kinds = {q.letter: q.kind for q in qchains}
    rows = []
    for p in pairs:
        xi, ei = side_coord(view, kinds, p["chain_i"], p["res_i"], p.get("atom_i"))
        xj, ej = side_coord(view, kinds, p["chain_j"], p["res_j"], p.get("atom_j"))
        label = (
            f"{p['chain_i']}:{p['res_i']}{'.' + p['atom_i'] if p.get('atom_i') else ''}-"
            f"{p['chain_j']}:{p['res_j']}{'.' + p['atom_j'] if p.get('atom_j') else ''}"
        )
        if ei or ej:
            rows.append(dict(pair=label, weight=p["weight"], distance="", threshold="", satisfied="", status=ei or ej))
            continue
        d = float(np.linalg.norm(xi - xj))
        if p["weight"] == 0:
            rows.append(
                dict(pair=label, weight=0.0, distance=round(d, 2), threshold="", satisfied="", status="ambiguous")
            )
            continue
        if p["weight"] < 0:
            thr, ok = far_threshold, d > far_threshold
        else:
            thr = pair_threshold(kinds[p["chain_i"]], kinds[p["chain_j"]])
            ok = d < thr
        rows.append(
            dict(pair=label, weight=p["weight"], distance=round(d, 2), threshold=thr, satisfied=int(ok), status="ok")
        )
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("structures", nargs="+", help="PDB / mmCIF files (prediction or reference)")
    ap.add_argument("--input-json", required=True, help="the input JSON the structures were predicted from")
    ap.add_argument("--name", help="entry name when the input JSON holds several")
    ap.add_argument("--pairs-json", help="take conditioning.contact_pairs from this input JSON instead")
    ap.add_argument(
        "--chain-map",
        action="append",
        default=[],
        metavar="Q=REF",
        help="force query chain Q onto structure chain REF (repeatable)",
    )
    ap.add_argument(
        "--far-threshold",
        type=float,
        default=60.0,
        help="distance above which a weight<0 pair counts as satisfied (training value 60 A, "
        "configs_data.py contact_no_interaction_threshold)",
    )
    ap.add_argument("--out", help="per-structure TSV")
    ap.add_argument("--per-pair", help="per-pair TSV (one row per structure x pair)")
    a = ap.parse_args()

    _, entry = load_entry(a.input_json, a.name)
    qchains = query_chains(entry)
    src = entry if not a.pairs_json else load_entry(a.pairs_json, a.name)[1]
    pairs = normalise_pairs((src.get("conditioning") or {}).get("contact_pairs") or [])
    if not pairs:
        sys.exit("no conditioning.contact_pairs in the input")
    cmap = dict(x.split("=", 1) for x in a.chain_map)

    summary, per_pair = [], []
    for s in a.structures:
        view, _ = query_view(load_residues(s), qchains, cmap)
        rows = satisfaction(view, qchains, pairs, a.far_threshold)
        mapped = [r for r in rows if r["status"] == "ok"]
        n_amb = sum(r["status"] == "ambiguous" for r in rows)
        n_in = [r for r in mapped if r["weight"] > 0]
        n_far = [r for r in mapped if r["weight"] < 0]
        sat = sum(r["satisfied"] for r in mapped)
        summary.append(
            dict(
                structure=s,
                n_pairs=len(rows),
                n_unmapped=len(rows) - len(mapped) - n_amb,
                n_ambiguous=n_amb,
                in_satisfied=sum(r["satisfied"] for r in n_in),
                in_total=len(n_in),
                far_satisfied=sum(r["satisfied"] for r in n_far),
                far_total=len(n_far),
                satisfied_fraction=round(sat / len(mapped), 4) if mapped else "",
            )
        )
        per_pair += [dict(structure=s, **r) for r in rows]
        for r in rows:
            if r["status"] not in ("ok", "ambiguous"):
                print(f"[unmapped] {Path(s).name}: {r['pair']}: {r['status']}", file=sys.stderr)

    cols = list(summary[0])
    print("\t".join(cols))
    for r in summary:
        print("\t".join(str(r[c]) for c in cols))
    for path, rows in ((a.out, summary), (a.per_pair, per_pair)):
        if path:
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
