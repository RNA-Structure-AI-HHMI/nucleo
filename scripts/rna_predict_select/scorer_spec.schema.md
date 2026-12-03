# scorer_spec.json: schema reference

The machine-parseable scoring spec the skill writes from the brief and the engine
(`scripts/rna_predict_select/score_pool.py`) consumes. Keep it a thin SPEC (positions + clause kind +
weights) and let the reusable detectors do the geometry.

## Top level
| key | type | meaning |
|---|---|---|
| `target` | str | target id (for logging) |
| `sequence` | str | optional; for a sanity check (len, alphabet) |
| `ligand` | obj | optional (holo): `{resname, ring_atoms:[...], amide_atoms:[...]}`: the recognition group (e.g. nicotinamide for NMN/NAD) |
| `diversity_tm` | float | USalign C1' TM above which two picks are "the same fold" (default 0.85) |
| `clauses` | list | the geometric features (below) |
| `function_critical` | list | interactions the literature says are REQUIRED for function, each with the experiment that establishes it. Audited on the SHIPPED bundle (see below). **Set it to `[]` explicitly if the target has none, with a non-empty `function_critical_reason`** (the audit exits 2 on an unexplained `[]`), so the question is on the record as asked: `"function_critical": [], "function_critical_reason": "no mutational data on the binding site"`. |

## Clause
| key | type | meaning |
|---|---|---|
| `name` | str | column name in the scored TSV (`cl_<name>`) |
| `type` | enum | detector (below) |
| `kind` | enum | `gate` (hard necessary; failing any → `gate_pass=0`), `rank` (continuous; `weight*value` → composite), `flag` (advisory; recorded only) |
| `positions` | list | residue ids (1-based author numbering) or `[i,j]` pairs, per type |
| `weight` | float | for `rank` clauses (default 1.0) |
| `threshold` | int | for `gate`/`flag` pass test (default: all positions) |
| `coplanar` | bool | (multiplet) require ring coplanarity for `formed` |

## Clause types → detector (DSSR and geometry, combined per detector)
| type | positions | value ∈ [0,1] | use for |
|---|---|---|---|
| `pairs` | list of `[i,j]` | n_formed / total | helix / **pseudoknot** / kissing loop |
| `a_minor` | list of adenine ids | n_engaged / n | A-minor / minor-groove triplex |
| `multiplet` | 3–4 ids | 1 if formed else n_hb_pairs/(k−1) | **base triple / quartet** (tetrad) |
| `stacking` | list of `[i,j]` | fraction stacked | base-stack platforms |
| `ligand_pocket` | (uses `ligand`) | pocket H-bond + stack | small-molecule recognition |
| `ligand_sandwich` | (uses `ligand`) | 1 sandwich / 0.5 one-sided | ligand engulfment (both faces) |

`validity` (chain breaks / missing) is ALWAYS computed → `valid`. The composite selector
(`select_picks.py --expert composite`) orders `gate_pass → composite → pLDDT → valid → TM-diversity`:
validity only breaks ties.

## Authoring guidance
- Keep **physics** clauses (validity, clashes) as hard gates. Demote **hypotheses**
  ("must contain feature X") to weighted `rank` clauses unless X is a near-certain
  covariation/catalytic constraint: a hard gate that empties the pool is a spec error.
- **A third category: a FUNCTION-DETERMINING interaction**, one a mutational study shows is
  required (a mutant that abolishes binding/activity while leaving the fold intact). It is
  neither physics nor hypothesis. An aggregate gate that folds it in (`threshold: 8 of 10`
  triples) lets a model pass without it. Such an interaction gets its **own `kind: gate`
  with `threshold == len(positions)`** (the schema default; do not override it here), plus a
  gate, not a flag, on the partner reading it.
- **"It might empty the pool" is not a reason to soften it.** An empty function-critical gate is
  an ESCALATION signal (conditioning / ITT), not a spec error, and a large pool often already
  holds models that form the interaction.
- Put the **class-defining tertiary feature** (the pseudoknot, the quartet, the ligand pose) at the
  highest `weight`. Scaffold helices are `flag`s.
- Set `positions` from the brief's mechanism in the prediction's own numbering. **Validate** the
  clause fires on a reference structure before trusting the pool ranking.
- Worked example: `examples/r2390_spec.json` (NAD+-II riboswitch: PK rank w=2, A-minor rank w=1,
  P1 flag, NAD pocket flag; no hard gate).

## `function_critical`: the output audit

Clauses steer *selection*; `function_critical` gates *what ships*. `audit_function_critical.py` checks
it against the final bundle, so it catches a mis-levelled clause **regardless of how the author
classified the clause**, which a clause-authoring rule cannot.

```jsonc
"function_critical": [{
  "id": "cgc_triple_forms",
  "requirement": "The C+*G-C Hoogsteen triple C12(B)+ . G37(C) - C8(C) must form.",
  "evidence": "Brown 2016 PNAS 113:14013, Mut3: swapping it for an isosteric U*A-U leaves the
               triplex INTACT and abolishes binding.",          // the EXPERIMENT, not an assertion
  "check": {"type": "atom_pairs",
            "pairs": [["B",12,"N3","C",37,"N7"], ["B",12,"N4","C",37,"O6"]],
            "max_distance": 3.5, "require": "all"},
  "min_models": 5                                                // of the bundle; default = all
}]
```

| check `type` | fields | use |
|---|---|---|
| `atom_pairs` | `pairs` (`[ch,res,atom,ch,res,atom]`), `max_distance`, `require` ∈ {all, any} | a specific H-bond / base pair / triple must form |
| `partner_contact` | `residues`, `atom_scope` ∈ {base, any}, `max_distance`, `min_residues`, **`partner_residues`** | a partner chain must READ a site |
| **`dssr_pair`** | `nt1`, `nt2`, `lw_contains`, `forbid_partners`, `require_multiplet` | DSSR must **annotate** the pair: a categorical test no restraint can game |

**`dssr_pair` exists because an output audit must not measure a quantity a restraint was told to
satisfy.** A relax that restrains the atom pairs an `atom_pairs` check tests undermines the
independence of that distance-only check: it then tends to separate relaxed from unrelaxed rather than
correct from incorrect. A
Leontis-Westhof annotation is categorical and no restraint enforces it. Prefer `dssr_pair` for any
feature you also restrain during relax, and use `require_multiplet` so the check asserts the
interaction EXISTS rather than that one of its layers does.

**`partner_residues` (a whitelist, `[[chain,resnum],…]`) is not optional when the brief names a
binding face.** Without a whitelist, contacts from any partner residue can satisfy `partner_contact`,
a disordered insert included. The checker keeps per-residue identity and reports which
residue satisfied it (`B12<-ARG382`).

**`atom_scope` is load-bearing.** When the experiments change base chemistry while preserving the
shape (a mutant that keeps the triplex), only base contact is consistent with them: a model that
touches only the site's backbone fails `atom_scope: "base"` and would pass `atom_scope: "any"`.

**Run it**: `audit_function_critical.py --spec scorer_spec.json --bundle final/shipped`.
Non-zero exit = do not ship.

