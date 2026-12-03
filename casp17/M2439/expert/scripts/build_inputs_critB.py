#!/usr/bin/env python3
"""Emit Nucleo conditioning inputs that encode the constructed CRIT-B model geometry.

🚨 Why the token-3D route here is a combined CIF and NOT `A.templates.csv`:
`infer_data_pipeline_rna._build_conditioning_features` (line ~688) drops `template_csv_files`
whenever `template_cif` is also present -- and the iter04 arms set BOTH.  The gen logs confirm it:
    WARNING ... Both template_cif and template_csv_files were supplied ...; using template_cif and
             ignoring template_csv_files.
    INFO    ... Template from scaffold_prot_c1.cif: 1 slot(s), 254 mapped tokens   <- protein only
So the iter04 "core-pinned" RNA CSV never reached the model.  We therefore fold the RNA rows INTO
the template CIF (chain A = C1' pseudo-atoms, chain B = the protein CA->C1' pin, copied verbatim),
which is the mechanism `projects/CAMPAIGN/scripts/build_protein_pin.py` already uses.
The equivalent CSVs are still written for provenance / for a CSV-only (no template_cif) cell.

Outputs (under experiments/critB_atomtpl/):
  inputs/tpl/critB_core_bulge_prot_c1.cif   token-3D: core + P4 + constructed 151-156 (+ protein)
  inputs/tpl/critB_core_bulge.templates.csv same rows, CSV form (only usable without template_cif)
  inputs/tpl/critB_atom_tight.cif           atom-level: A152,A153 + G83.C180 + C84.G179
  inputs/tpl/critB_atom_wide.cif            atom-level: 151-154 + 82-85 + 178-181
  inputs/<arm>/{bare_input.json,A.templates.csv,*.a3m,*.MSA.fasta}
  fleet_spec_atomtpl.yaml                   ITT ckpt with use_atom_template: true
"""
import csv, json, os, shutil, sys
import gemmi

ROOT = "$NUCLEO_REPO"
CAMP = f"{ROOT}/projects/CAMPAIGN"
EXP = (f"{ROOT}/projects/CAMPAIGN/iterations/iter04_expert_r2/"
       f"experiments/critB_atomtpl")
TARGET = f"{EXP}/target/critB_target_v2.pdb"
PROT_C1 = f"{CAMP}/templates_src/scaffold_prot_c1.cif"
SRC_IN = f"{CAMP}/fleet_inputs/M1439_hedge_reg1"
OUT = f"{EXP}/inputs"
TPL = f"{OUT}/tpl"

PIN = set(range(25, 102)) | set(range(166, 289))     # iter04 core pin (includes P4 82-87/176-181)
BULGE = set(range(151, 157))                          # the constructed A-rich bulge
TOKEN_FILL = PIN | BULGE
ATOM_TIGHT = [152, 153, 83, 180, 84, 179]
ATOM_WIDE = [151, 152, 153, 154, 82, 83, 84, 85, 178, 179, 180, 181]
RNA_RES = {"A", "U", "G", "C"}


def read_rna(pdb):
    res = {}
    order = []
    for l in open(pdb):
        if not l.startswith("ATOM") or l[21] != "A":
            continue
        rn = l[17:20].strip()
        if rn not in RNA_RES:
            continue
        r = int(l[22:26])
        if r not in res:
            res[r] = {"rn": rn, "atoms": []}
            order.append(r)
        res[r]["atoms"].append((l[12:16].strip(), l[76:78].strip() or l[12:16].strip()[0],
                                (float(l[30:38]), float(l[38:46]), float(l[46:54]))))
    return res, order


def c1_chain(res, resids, chain_id="A"):
    ch = gemmi.Chain(chain_id)
    n = 0
    for r in sorted(resids):
        if r not in res:
            continue
        c1 = next((a for a in res[r]["atoms"] if a[0] == "C1'"), None)
        if c1 is None:
            continue
        nr = gemmi.Residue(); nr.name = res[r]["rn"]; nr.seqid = gemmi.SeqId(str(r))
        na = gemmi.Atom(); na.name = "C1'"; na.element = gemmi.Element("C")
        na.pos = gemmi.Position(*c1[2]); na.occ = 1.0; na.b_iso = 0.0
        nr.add_atom(na); ch.add_residue(nr); n += 1
    return ch, n


def allatom_chain(res, resids, chain_id="A"):
    ch = gemmi.Chain(chain_id)
    na_tot = 0
    for r in sorted(resids):
        nr = gemmi.Residue(); nr.name = res[r]["rn"]; nr.seqid = gemmi.SeqId(str(r))
        for name, elem, xyz in res[r]["atoms"]:
            a = gemmi.Atom(); a.name = name
            a.element = gemmi.Element(elem if elem else name[0])
            a.pos = gemmi.Position(*xyz); a.occ = 1.0; a.b_iso = 0.0
            nr.add_atom(a); na_tot += 1
        ch.add_residue(nr)
    return ch, na_tot


def prot_chain_from_cif(path):
    st = gemmi.read_structure(path)
    st.setup_entities()
    ch = gemmi.Chain("B")
    for c in st[0]:
        for r in c:
            nr = gemmi.Residue(); nr.name = r.name; nr.seqid = gemmi.SeqId(str(r.seqid.num))
            for a in r:
                na = gemmi.Atom(); na.name = a.name; na.element = a.element
                na.pos = a.pos; na.occ = 1.0; na.b_iso = 0.0
                nr.add_atom(na)
            ch.add_residue(nr)
    return ch, sum(1 for _ in ch)


def write_cif(chains, path):
    st = gemmi.Structure(); st.add_model(gemmi.Model("1"))
    for ch in chains:
        st[0].add_chain(ch)
    st.setup_entities()
    st.make_mmcif_document().write_file(path)


def write_csv(res, order, fill, path):
    n = max(order)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ID", "resname", "resid", "x_1", "y_1", "z_1", "x_2", "y_2", "z_2"])
        k = 0
        for r in range(1, n + 1):
            c1 = None
            if r in res:
                c1 = next((a for a in res[r]["atoms"] if a[0] == "C1'"), None)
            if r in fill and c1 is not None:
                x, y, z = c1[2]
                w.writerow([f"q_{r}", res[r]["rn"], r, f"{x:.3f}", f"{y:.3f}", f"{z:.3f}", "", "", ""])
                k += 1
            else:
                w.writerow([f"q_{r}", res.get(r, {}).get("rn", "N"), r, "", "", "", "", "", ""])
    return k, n


def mappings(resids, chain="A"):
    return [{"template_chain": chain, "template_res": int(r),
             "query_chain": chain, "query_res": int(r)} for r in sorted(resids)]


ARMS = {
    # PRIMARY: token-3D (core + P4 + constructed bulge) AND the atom-level motif
    "critB_t3d_at": dict(tpl="critB_core_bulge_prot_c1.cif", atom="critB_atom_tight.cif",
                         atom_res=ATOM_TIGHT, contacts=[(312, 261, 0.8)]),
    # token-3D only -- isolates the C1'-level pin of the constructed bulge
    "critB_t3d": dict(tpl="critB_core_bulge_prot_c1.cif", atom=None,
                      atom_res=None, contacts=[(312, 261, 0.8)]),
    # atom-template only (protein pin unchanged) -- isolates the atom-level channel
    "critB_at": dict(tpl=PROT_C1, atom="critB_atom_tight.cif",
                     atom_res=ATOM_TIGHT, contacts=[(312, 261, 0.8)]),
    # atom-template, wider footprint
    "critB_t3d_atwide": dict(tpl="critB_core_bulge_prot_c1.cif", atom="critB_atom_wide.cif",
                             atom_res=ATOM_WIDE, contacts=[(312, 261, 0.8)]),
}


def main():
    os.makedirs(TPL, exist_ok=True)
    res, order = read_rna(TARGET)
    print(f"[target] {TARGET}: {len(order)} RNA residues")

    # --- token-3D combined CIF ---
    rna_ch, nrna = c1_chain(res, TOKEN_FILL)
    prot_ch, nprot = prot_chain_from_cif(PROT_C1)
    p_t3d = f"{TPL}/critB_core_bulge_prot_c1.cif"
    write_cif([rna_ch, prot_ch], p_t3d)
    print(f"[token-3D] {p_t3d}: RNA chain A {nrna} C1' residues "
          f"(core {len(PIN)} + bulge {len(BULGE)}), protein chain B {nprot}")

    # --- the same rows as a CSV (provenance / CSV-only cells) ---
    p_csv = f"{TPL}/critB_core_bulge.templates.csv"
    k, n = write_csv(res, order, TOKEN_FILL, p_csv)
    print(f"[token-3D csv] {p_csv}: {k}/{n} rows filled")

    # --- atom-level template CIFs ---
    for tag, rl in [("tight", ATOM_TIGHT), ("wide", ATOM_WIDE)]:
        ch, na = allatom_chain(res, rl)
        p = f"{TPL}/critB_atom_{tag}.cif"
        write_cif([ch], p)
        print(f"[atom-tpl] {p}: {len(rl)} residues {sorted(rl)}, {na} atoms")

    # --- per-arm input dirs ---
    spec0 = json.load(open(f"{SRC_IN}/bare_input.json"))
    for arm, cfg in ARMS.items():
        d = f"{OUT}/{arm}"
        os.makedirs(d, exist_ok=True)
        for name, tgt in [("A.a3m", f"{CAMP}/MSA/M1439_A.a3m"),
                          ("A.MSA.fasta", f"{CAMP}/MSA/M1439_A.a3m"),
                          ("B.a3m", f"{CAMP}/fleet_inputs/M1439_expert/B.a3m"),
                          ("B.MSA.fasta", f"{CAMP}/fleet_inputs/M1439_expert/B.a3m")]:
            p = f"{d}/{name}"
            if os.path.islink(p) or os.path.exists(p):
                os.remove(p)
            os.symlink(tgt, p)
        # fleet_predict still wants a per-chain CSV in INPUT_TEMPLATES_DIR; it will be
        # overridden by template_cif (see module docstring) but must exist.
        shutil.copy(p_csv, f"{d}/A.templates.csv")

        spec = json.loads(json.dumps(spec0))
        cond = spec[0]["conditioning"]
        tpl_path = cfg["tpl"] if os.path.isabs(cfg["tpl"]) else f"{TPL}/{cfg['tpl']}"
        cond["template_cif"] = tpl_path
        if "core_bulge" in tpl_path:
            cond["template_chain_mapping"] = {"A": "A", "B": "B"}
            cond["template_residue_offset"] = {"A": 0, "B": 0}
        else:
            cond["template_chain_mapping"] = {"B": "B"}
            cond["template_residue_offset"] = {"B": 0}
        cond["template_unified_slot"] = False       # RNA fold + protein fold pinned; docking FREE
        cond.pop("template_csv_files", None)
        if cfg["atom"]:
            cond["atom_template_cif"] = f"{TPL}/{cfg['atom']}"
            cond["atom_template_mappings"] = mappings(cfg["atom_res"])
        else:
            cond.pop("atom_template_cif", None)
            cond.pop("atom_template_mappings", None)
        cond["contact_pairs"] = [{"chain_i": "A", "res_i": i, "chain_j": "B", "res_j": j,
                                  "weight": w} for i, j, w in cfg["contacts"]]
        json.dump(spec, open(f"{d}/bare_input.json", "w"), indent=1)
        print(f"[arm] {arm}: template_cif={os.path.basename(tpl_path)} "
              f"atom_template={cfg['atom']} contacts={cfg['contacts']}")

    # --- fleet spec with the atom-template channel ON ---
    spec_yaml = f"""name: m1439_critB_atomtpl
description: >
  CRIT-B atom-template cell. Same ITT checkpoint the iter04 pool already uses --
  RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999 -- which comes from
  the v341 3cond p=0.95 run, the FIRST Nucleo training run whose atom-template channel measurably fires
  (docs/CASP/07_infrastructure.md). Verified present in the checkpoint: input_embedder.
  atom_template_mlp/mask_embed/out_proj and diffusion_module.atom_attention_encoder.
  atom_template_* with T=3 -- matching configs_base.max_atom_templates=3, so no silent fresh-init.
  The only change vs m1439_expert3_itt.yaml is use_atom_template: true.
checkpoints:
  - id: ITT_contact_atomT
    ckpt_dir: release_data/checkpoints
    model_name: RNAnix-ITT-base_MSA_3DT_atomT_contact_fromscratch_p@0.95_step@23999_ema_0.999
    use_msa: true
    use_template: true
    use_contact: true
    rnaonly: false
    use_atom_template: true
"""
    p = f"{EXP}/fleet_spec_atomtpl.yaml"
    open(p, "w").write(spec_yaml)
    print(f"[spec] {p}")


if __name__ == "__main__":
    main()
