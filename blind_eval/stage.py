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

"""Stage the inputs of a blind set: per target an input JSON, one MSA per chain and the template candidates, from what
you supply, computing the rest as LSF jobs.

  python blind_eval/stage.py submit SET    read SET/targets.tsv; copy what you supplied; submit the missing MSAs and
                                           template searches (once: a piece already staged or submitted is skipped)
  python blind_eval/stage.py status SET    stage what has finished (rMSA -> a3m, protein MSA paths) and report;
                                           write each ready target's MANIFEST.tsv and SET/inputs/targets.tsv

SET/targets.tsv (tab-separated, header): target, input_json or sequence, reference, cutoff, and optional description,
msa_dir, templates_dir. A sequence is one RNA chain; an input JSON can hold any chains (its `name` is replaced by the
target). msa_dir holds <L>.a3m per RNA chain (and <L>.protein.unpaired.a3m per protein chain); an RNA entry's
unpairedMsaPath in the JSON counts as supplied too. templates_dir holds <L>.templates.csv[.gz] per RNA chain and is
then used by every arm, as are the CSVs an input JSON names in conditioning.template_csv_files and a template CIF
(conditioning.template_cif with its mapping keys: kept as the target's user template). Paths may hold ${VARS} and are
taken as absolute, else relative to the set folder, the working directory or the repository. Chain letters as the
pipeline assigns them (scripts/rna_predict_select/preflight_input.py).

Computed when missing (--no-msa / --no-templates skip them; the arm then runs MSA-free / template-free, flagged):
  RNA MSA       scripts/msa/rmsa_one.sh (rMSA, cached by sequence in $NUCLEO_RMSA_CACHE; hours for long chains)
  protein MSA   scripts/msa/protein_msa_one.sh (sends the sequence to the public ColabFold server)
  templates     MMseqs (scripts/templates/mmseqs_one.py on $NUCLEO_MMSEQS_TEMPLATE_DB; structures released strictly
                before the cutoff). Set the cutoff before the target's release.
Each computed piece leaves a .done or .failed marker in SET/stage/<T>/; status reports a failed job with its log.
Output, SET/inputs/<T>/: input.json, msa/, templates_mmseqs/ (or templates_user/), README.md, MANIFEST.tsv;
SET/inputs/targets.tsv: the agentic benchmark's target table plus `reference` (new_campaign.sh --inputs).
Light work only: run it from the repository root in the nucleo env, with the NUCLEO_* variables exported (the
jobs inherit them); the searches go to LSF ($NUCLEO_CPU_QUEUE and $NUCLEO_LSF_PROJECT when set)."""

import argparse, csv, gzip, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts/rna_predict_select"))
from preflight_input import physical_chains  # noqa: E402

NAMES = ("target", "reference", "cutoff")


def sh(cmd, **kw):
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, text=True, capture_output=True, **kw).stdout


def query(path):
    """First sequence of an a3m / fasta, gaps removed, upper case, T -> U."""
    op = gzip.open if str(path).endswith(".gz") else open
    s, seen = [], False
    with op(path, "rt") as fh:
        for ln in fh:
            if ln.startswith(">"):
                if seen:
                    break
                seen = True
                continue
            s.append(ln.strip())
    return "".join(c for c in "".join(s) if c.isalpha() and not c.islower()).upper().replace("T", "U")


def resolve(p, base):
    p = Path(os.path.expandvars(str(p)))
    for c in (p,) if p.is_absolute() else (base / p, Path.cwd() / p, REPO / p):
        if c.exists():
            return c.resolve()
    raise SystemExit(f"not found: {p}")


def read_targets(S):
    rows = list(csv.DictReader(open(S / "targets.tsv"), delimiter="\t"))
    for r in rows:
        miss = [k for k in NAMES if not r.get(k)]
        if miss or not (r.get("input_json") or r.get("sequence")):
            raise SystemExit(f"targets.tsv row {r.get('target')}: needs {miss or 'input_json or sequence'}")
    return rows


def lsf_site_args():
    """-q / -P from $NUCLEO_CPU_QUEUE / $NUCLEO_LSF_PROJECT; unset, LSF uses its default queue and project."""
    q, proj = os.environ.get("NUCLEO_CPU_QUEUE"), os.environ.get("NUCLEO_LSF_PROJECT")
    return (["-q", q] if q else []) + (["-P", proj] if proj else [])


def lsf(name, log, cmd, marker, n=1, wall="4:00"):
    """Submit cmd; it leaves <marker>.done on success, <marker>.failed otherwise (status reads them)."""
    for x in (".done", ".failed"):
        Path(f"{marker}{x}").unlink(missing_ok=True)
    wrapped = f"( {cmd} ) && touch {marker}.done || touch {marker}.failed"
    out = sh(["bsub", *lsf_site_args(), "-n", str(n), "-W", wall, "-J", name, "-o", str(log), "bash", "-c", wrapped])
    Path(f"{marker}.job").write_text(out.strip())
    return out.strip()


def job_state(marker):
    """done / failed / running / none for a piece submitted with lsf()."""
    if Path(f"{marker}.done").exists():
        return "done"
    if Path(f"{marker}.failed").exists():
        return "failed"
    if not Path(f"{marker}.job").exists():
        return "none"
    jid = (
        "".join(c for c in Path(f"{marker}.job").read_text().split("<")[1].split(">")[0] if c.isdigit())
        if "<" in Path(f"{marker}.job").read_text()
        else ""
    )
    st = (
        subprocess.run(["bjobs", "-noheader", "-o", "stat", jid], capture_output=True, text=True).stdout.strip()
        if jid
        else ""
    )
    return "running" if st in ("PEND", "RUN", "PSUSP", "USUSP", "SSUSP") else "failed"


TPL_CIF_KEYS = (
    "template_cif",
    "template_chain_mapping",
    "template_residue_offset",
    "template_residue_map",
    "template_slot_groups",
)


def warn_descriptions(rows):
    """The Agentic Folding's research starts from each target's description; new_campaign.sh refuses a set without."""
    empty = [r["target"] for r in rows if not (r.get("description") or "").strip()]
    if empty:
        print(
            f"WARNING: no description for {', '.join(empty)}: the fleet and checkpoint arms do not need one, but an "
            "agentic campaign on this set is refused until targets.tsv describes every target (what the RNA is, "
            "one line)"
        )


def submit(S, a):
    """`submit SET`: write each target's input JSON, copy what was supplied, and submit the missing MSAs and
    template searches as LSF jobs."""
    warn_descriptions(read_targets(S))
    stage = S / "stage"
    stage.mkdir(exist_ok=True)
    for r in read_targets(S):
        T = r["target"]
        D = S / "inputs" / T
        L = stage / T
        for d in (D / "msa", L):
            d.mkdir(parents=True, exist_ok=True)
        (D / "MANIFEST.tsv").unlink(missing_ok=True)  # status writes it again once every piece is in
        if r.get("input_json"):
            src = resolve(r["input_json"], S)
            base = src.parent
            blocks = json.load(open(src))
        else:
            base, blocks = (
                S,
                [
                    {
                        "name": T,
                        "sequences": [
                            {"rnaSequence": {"sequence": r["sequence"].upper().replace("T", "U"), "count": 1}}
                        ],
                    }
                ],
            )
        blocks = blocks[:1]
        blocks[0]["name"] = T
        cond = blocks[0].get("conditioning") or {}
        given_tpl = {k: resolve(v, base) for k, v in (cond.get("template_csv_files") or {}).items()}
        given_cif = {k: cond[k] for k in TPL_CIF_KEYS if k in cond}
        for k in ("template_csv_files", "template_max_slots", "template_gate") + TPL_CIF_KEYS:  # each arm sets its own
            cond.pop(k, None)
        if cond:
            blocks[0]["conditioning"] = cond
        else:
            blocks[0].pop("conditioning", None)
        chains = physical_chains(blocks)
        msa_dir = resolve(r["msa_dir"], S) if r.get("msa_dir") else None
        first_copy = {}  # id(entry) -> the MSA staged for its first copy (count > 1 lists one entry for every copy)
        for letter, kind, seq, ent in chains:
            if kind == "rna":
                out = D / "msa" / f"{letter}.a3m"
                if first_copy.get(id(ent)):  # a further copy: the first copy's supplied MSA
                    given = first_copy[id(ent)]
                elif ent.get("unpairedMsa"):  # an inline MSA
                    out.write_text(ent.pop("unpairedMsa"))
                    given = out
                elif msa_dir:
                    given = msa_dir / f"{letter}.a3m"
                    if not given.exists():
                        raise SystemExit(
                            f"{T}: msa_dir {msa_dir} has no {letter}.a3m (chain {letter}); supply it or leave msa_dir empty"
                        )
                else:
                    given = resolve(ent["unpairedMsaPath"], base) if ent.get("unpairedMsaPath") else None
                if given:
                    assert query(given) == seq.upper(), f"{T} {letter}: the MSA's query row is not the chain sequence"
                    if given != out:
                        shutil.copyfile(given, out)
                    (L / f"{letter}.rmsa").unlink(missing_ok=True)  # a supplied MSA replaces a pending rMSA
                    first_copy.setdefault(id(ent), out)
                elif not out.exists() and not a.no_msa:
                    name = "bl_" + hashlib.sha1(seq.upper().encode()).hexdigest()[:12]
                    print(
                        sh(["bash", str(REPO / "scripts/msa/rmsa_one.sh"), name, seq]).strip()
                        or f"{T} {letter}: rMSA {name} cached or running"
                    )
                    (L / f"{letter}.rmsa").write_text(name)
                ent.pop("unpairedMsaPath", None)
            elif kind == "protein":
                if id(ent) in first_copy:  # a further copy: the entry's MSA is set once, for every copy
                    continue
                first_copy[id(ent)] = None
                out = D / "msa" / f"{letter}.protein.unpaired.a3m"
                if (
                    ent.get("unpairedMsa") or ent.get("pairedMsaPath") or ent.get("pairedMsa")
                ):  # supplied inline / paired: keep as given
                    for k in ("pairedMsaPath",):
                        if ent.get(k):
                            ent[k] = str(resolve(ent[k], base))
                    if ent.get("unpairedMsaPath"):
                        ent["unpairedMsaPath"] = str(resolve(ent["unpairedMsaPath"], base))
                    continue
                given = (
                    resolve(ent["unpairedMsaPath"], base)
                    if ent.get("unpairedMsaPath")
                    else (msa_dir / f"{letter}.protein.unpaired.a3m" if msa_dir else None)
                )
                if given and given.exists():
                    shutil.copyfile(given, out)
                    ent.pop("unpairedMsaPath", None)
                elif not out.exists() and not a.no_msa and job_state(L / f"protein_{letter}") in ("none", "failed"):
                    j = lsf(
                        f"blmsa_{T}_{letter}",
                        L / f"protein_{letter}.%J.out",
                        f"cd {REPO} && bash scripts/msa/protein_msa_one.sh {seq} {out}",
                        L / f"protein_{letter}",
                        wall="2:00",
                    )
                    print(f"{T} {letter}: protein MSA {j}")
        json.dump(blocks, open(D / "input.json", "w"), indent=1)
        if r.get("templates_dir") or given_tpl or given_cif:
            U = D / "templates_user"
            U.mkdir(exist_ok=True)
            if given_cif:  # a template CIF and its mapping: predict_job.sh merges them into the arm's input
                cif = resolve(given_cif["template_cif"], base)
                shutil.copyfile(cif, U / ("template" + "".join(cif.suffixes)))
                given_cif["template_cif"] = str(U / ("template" + "".join(cif.suffixes)))
                json.dump(given_cif, open(U / "conditioning.json", "w"), indent=1)
            elif r.get("templates_dir"):
                td = resolve(r["templates_dir"], S)
                for letter, kind, _, _ in chains:
                    if kind == "rna":
                        f = next(
                            (
                                td / f"{letter}{x}"
                                for x in (".templates.csv", ".templates.csv.gz")
                                if (td / f"{letter}{x}").exists()
                            ),
                            None,
                        )
                        if f is None:
                            raise SystemExit(f"{T}: templates_dir {td} has no {letter}.templates.csv[.gz]")
                        shutil.copyfile(f, U / f.name)
            else:  # the input JSON's own template CSVs
                for letter, f in given_tpl.items():
                    shutil.copyfile(f, U / (f"{letter}.templates.csv" + (".gz" if str(f).endswith(".gz") else "")))
        elif not a.no_templates and job_state(L / "templates") in ("none", "failed"):
            db = os.environ["NUCLEO_MMSEQS_TEMPLATE_DB"]
            cmd = (
                f"cd {REPO} && export OMP_NUM_THREADS=4 && rm -rf {D}/templates_mmseqs && "
                f"{sys.executable} scripts/templates/mmseqs_one.py --input {D}/input.json --cutoff {r['cutoff']} --db {db} --out {D}/templates_mmseqs --threads 4"
            )
            j = lsf(f"bltpl_{T}", L / "templates.%J.out", cmd, L / "templates", n=4, wall="6:00")
            print(f"{T}: templates {j}")
    print("submitted; check with: python blind_eval/stage.py status", S)


def rmsa_running(name):
    return bool(
        subprocess.run(
            ["bjobs", "-noheader", "-J", f"rmsa_{name}", "-o", "stat"], capture_output=True, text=True
        ).stdout.strip()
    )


def status(S, a):
    """`status SET`: stage the finished jobs, report each target's pieces, and write MANIFEST.tsv and
    SET/inputs/targets.tsv for the targets that are ready."""
    rows, table, all_ok = read_targets(S), [], True
    for r in rows:
        T = r["target"]
        D = S / "inputs" / T
        L = S / "stage" / T
        blocks = json.load(open(D / "input.json"))
        chains = physical_chains(blocks)
        man, notes, ok = [("input.json", r.get("input_json") or "sequence")], [], True
        for letter, kind, seq, ent in chains:
            if kind == "rna":
                out = D / "msa" / f"{letter}.a3m"
                rm = L / f"{letter}.rmsa"
                if not out.exists() and rm.exists():
                    name = rm.read_text().strip()
                    cache = Path(os.environ["NUCLEO_RMSA_CACHE"])
                    if (cache / f"{name}.MSA.fasta").exists() or (cache / f"{name}.afa").exists():
                        sh(
                            [
                                sys.executable,
                                str(REPO / "scripts/msa/stage_msa.py"),
                                "--name",
                                name,
                                "--seq",
                                seq,
                                "--out",
                                str(out),
                            ]
                        )
                    elif not rmsa_running(name):
                        ok = False
                        notes.append(
                            f"{letter}: rMSA {name} ended without an MSA (logs in $NUCLEO_RMSA_CACHE/logs); rerun submit, or supply one"
                        )
                        continue
                if out.exists():
                    man.append((f"msa/{letter}.a3m", "rMSA" if rm.exists() else "supplied"))
                elif rm.exists():
                    ok = False
                    notes.append(f"{letter}: rMSA running")
                else:
                    out.write_text(f">query\n{seq}\n")
                    man.append((f"msa/{letter}.a3m", "query only (no MSA)"))
                    notes.append(f"chain {letter}: no MSA (query only)")
            elif kind == "protein":
                out = D / "msa" / f"{letter}.protein.unpaired.a3m"
                st = job_state(L / f"protein_{letter}")
                if (
                    ent.get("unpairedMsa")
                    or ent.get("pairedMsaPath")
                    or ent.get("pairedMsa")
                    or ent.get("unpairedMsaPath")
                ):
                    man.append((f"protein chain {letter}", "MSA supplied in input.json"))
                elif out.exists() and st != "running":
                    ent["unpairedMsaPath"] = str(out)
                    man.append((out.relative_to(D).as_posix(), "protein MSA"))
                elif st == "running":
                    ok = False
                    notes.append(f"{letter}: protein MSA running")
                else:
                    notes.append(
                        f"chain {letter}: protein without MSA"
                        + (f" (job failed, log {L}/protein_{letter}.*.out)" if st == "failed" else "")
                    )
        json.dump(blocks, open(D / "input.json", "w"), indent=1)
        tst = job_state(L / "templates")
        tdirs = [d for d in ("templates_user", "templates_mmseqs") if (D / d).is_dir()]
        if tst == "running":
            ok = False
            notes.append("templates running")
        elif tst == "failed":
            tdirs = [d for d in tdirs if d == "templates_user"]
            notes.append(f"template search failed (log {L}/templates.*.out): template-free unless supplied")
        elif not tdirs:
            notes.append("no templates (template-free)")
        if (D / "templates_user" / "conditioning.json").exists():
            man.append(("templates_user/conditioning.json", "supplied template CIF and its mapping"))
        man += [(d, "template candidates") for d in tdirs]
        all_ok &= ok
        print(f"{T:16s} {'ready' if ok else 'waiting':8s} {'; '.join(notes)}")
        if ok:
            with open(D / "MANIFEST.tsv", "w") as fh:
                fh.write("file\tsource\n" + "".join(f"{x}\t{y}\n" for x, y in man))
            desc = "; ".join(
                f"chain {l} = {k.upper() if k != 'protein' else 'protein'}"
                + (f" ({len(s)} {'aa' if k == 'protein' else 'nt'})" if s else "")
                for l, k, s, _ in chains
            )
            (D / "README.md").write_text(
                f"# Inputs for {T}\n\nStaged by blind_eval/stage.py (sources in MANIFEST.tsv). input.json: {desc}.\n\n"
                "- `msa/<chain>.a3m`: the RNA MSA of that chain (first record = query; a query-only file means no MSA); "
                "`msa/<chain>.protein.unpaired.a3m`: protein MSAs, already wired into input.json.\n"
                "- `templates_mmseqs/` (or `templates_user/`): per-chain template CSV candidates (MMseqs: released "
                "before the cutoff). Use them, none, or your own search.\n" + "".join(f"- Note: {n}.\n" for n in notes)
            )
            table.append(
                dict(
                    target=T,
                    part="blind",
                    component=S.name,
                    cutoff=r["cutoff"],
                    description=r.get("description", ""),
                    n_res=sum(len(s) for _, k, s, _ in chains if s),
                    n_chains=sum(1 for _, k, s, _ in chains if s),
                    ligands=", ".join(
                        sorted({e.get("ligand", e.get("ion", "")) for _, k, _, e in chains if k in ("ligand", "ion")})
                    )
                    or "none",
                    notes=" | ".join(notes),
                    reference=str(resolve(r["reference"], S)),
                )
            )
    if table:  # the ready targets; predict.sh and new_campaign.sh --inputs take these
        with open(S / "inputs" / "targets.tsv", "w") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(table, key=lambda x: x["n_res"]))
    print(f"{len(table)} of {len(rows)} ready ->", S / "inputs/targets.tsv")
    warn_descriptions(rows)
    return 0 if all_ok else 1


def arm_input(input_json, tpl_dir, out_json):
    """The input JSON of one arm (predict_job.sh). A supplied template CIF (tpl_dir/conditioning.json with
    template_cif, staged by submit) is merged into the input and written to out_json, which is returned; the arm then
    runs without --tpl-dir. Any other conditioning.json (the MMseqs2 search's record) is not merged: the arm reads
    tpl_dir's CSVs through --tpl-dir, and fleet_predict.py sets each member's template gate from the fleet spec."""
    cond_file = Path(tpl_dir) / "conditioning.json" if tpl_dir else None
    if not cond_file or not cond_file.is_file():
        return Path(input_json)
    cond = json.load(open(cond_file))
    if not cond.get("template_cif"):
        return Path(input_json)
    blocks = json.load(open(input_json))
    blocks[0].setdefault("conditioning", {}).update(cond)
    json.dump(blocks, open(out_json, "w"), indent=1)
    return Path(out_json)


if __name__ == "__main__":
    if sys.argv[1:2] == ["arm-input"]:  # predict_job.sh: arm-input INPUT_JSON TEMPLATE_DIR OUT_JSON; prints the input
        print(arm_input(*sys.argv[2:5]))
        sys.exit(0)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["submit", "status"])
    ap.add_argument("set_dir")
    ap.add_argument("--no-msa", action="store_true", help="do not compute missing MSAs (the chain runs MSA-free)")
    ap.add_argument("--no-templates", action="store_true", help="do not search templates (template-free)")
    a = ap.parse_args()
    S = Path(a.set_dir).resolve()
    sys.exit(submit(S, a) or 0 if a.cmd == "submit" else status(S, a))
