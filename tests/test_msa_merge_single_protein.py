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

"""data.merge_single_protein_paired_msa: with one unique protein sequence no species pairing applies, and with the
key off FeatureAssemblyLine drops that protein's paired MSA; on, the paired rows join the unpaired MSA (deduplicated).
Off equals a FeatureAssemblyLine built without the key; inputs with 2+ distinct protein sequences, or no paired MSA,
do not change; training never merges.
Run: PYTHONPATH=. python tests/test_msa_merge_single_protein.py
"""

from types import SimpleNamespace

import numpy as np

from nucleo.data.constants import PROTEIN_CHAIN, RNA_CHAIN
from nucleo.data.msa.msa_featurizer import (
    FeatureAssemblyLine,
    MSAFeaturizer,
    merge_single_protein_paired_msa_enabled,
    paired_msa_misfit,
)
from nucleo.data.msa.msa_utils import map_to_standard

PROT, PROT2, RNA = "ACDEFGHIKL", "MNPQRSTVWY", "ACGUACGU"
UNPAIRED = f">query\n{PROT}\n>u1\nACDEFGHIKM\n>u2\nACDEFGHIRL\n"
# the paired query, a row already in the unpaired MSA (u2, here with an insertion: dedup ignores insertions), two new rows
PAIRED = (
    f">query\n{PROT}\n>UniRef100_A 9606\nACDEFGHIaRL\n>UniRef100_B 10090\nWCDEFGHIKL\n"
    ">UniRef100_C 7227\nACDEFGHIKW\n"
)


def _meta(chains):
    meta = {}
    for aid, (ctype, seq, up, p) in enumerate(chains):
        meta[aid] = {
            "entity_id": str(aid + 1),
            "chain_id": "ABCDEFG"[aid],
            "sequence": seq,
            "chain_entity_type": ctype,
            "unpaired_msa": up,
            "paired_msa": p,
        }
    return meta


def _assemble(meta, merge, **kw):
    asym = np.concatenate([np.full(len(m["sequence"]), a) for a, m in meta.items()])
    res = np.concatenate([np.arange(1, len(m["sequence"]) + 1) for m in meta.values()])
    std = map_to_standard(asym, res, meta)
    if merge is None:
        return FeatureAssemblyLine(**kw).assemble(meta, std).to_dict()
    return FeatureAssemblyLine(merge_single_protein_paired_msa=merge, **kw).assemble(meta, std).to_dict()


def _same(a, b):
    assert set(a) == set(b), (sorted(a), sorted(b))
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        assert x.shape == y.shape and np.array_equal(x, y), k


def _prot_rows(f, n_prot=len(PROT)):
    return {tuple(r) for r in np.asarray(f["msa"])[:, :n_prot].tolist()}


def test_off_is_the_old_code():
    meta = _meta([(PROTEIN_CHAIN, PROT, UNPAIRED, PAIRED), (RNA_CHAIN, RNA, "", "")])
    _same(_assemble(meta, None), _assemble(meta, False))


def test_on_merges_and_dedups():
    meta = _meta([(PROTEIN_CHAIN, PROT, UNPAIRED, PAIRED), (RNA_CHAIN, RNA, f">q\n{RNA}\n>r1\nACGUACGA\n", "")])
    off, on = _assemble(meta, False), _assemble(meta, True)
    assert int(off["prot_unpair_num_alignments"]) == 3 and int(on["prot_unpair_num_alignments"]) == 5
    n_off = np.asarray(off["msa"]).shape[0]  # the (query-only) paired block's row + the unpaired rows
    assert np.asarray(on["msa"]).shape[0] == n_off + 2
    assert _prot_rows(off) < _prot_rows(on) and len(_prot_rows(on) - _prot_rows(off)) == 2
    # the order: the merge-off rows first (unchanged), then the paired-only rows in file order
    np.testing.assert_array_equal(np.asarray(on["msa"])[:n_off], np.asarray(off["msa"]))
    # the same as the paired text appended to the unpaired text, then dedup=True
    by_hand = _meta([(PROTEIN_CHAIN, PROT, UNPAIRED + PAIRED, ""), (RNA_CHAIN, RNA, f">q\n{RNA}\n>r1\nACGUACGA\n", "")])
    _same(on, _assemble(by_hand, False))
    # the RNA columns of the new protein-only rows carry the RNA query, as for every protein-only row
    assert (np.asarray(on["msa"])[n_off:, len(PROT) :] == np.asarray(on["msa"])[0, len(PROT) :]).all()


def test_homodimer_both_copies_merge():
    meta = _meta(
        [(PROTEIN_CHAIN, PROT, UNPAIRED, PAIRED), (PROTEIN_CHAIN, PROT, UNPAIRED, PAIRED), (RNA_CHAIN, RNA, "", "")]
    )
    on = _assemble(meta, True)
    assert int(on["prot_unpair_num_alignments"]) == 5
    m = np.asarray(on["msa"])
    assert np.array_equal(m[:, : len(PROT)], m[:, len(PROT) : 2 * len(PROT)])


def test_no_change_where_pairing_applies_or_no_paired_msa():
    p2 = f">query\n{PROT2}\n>UniRef100_A 9606\nMNPQRSTVWA\n>UniRef100_B 10090\nMNPQRSTVAY\n"
    two = _meta(
        [
            (PROTEIN_CHAIN, PROT, UNPAIRED, PAIRED),
            (PROTEIN_CHAIN, PROT2, f">q\n{PROT2}\n", p2),
            (RNA_CHAIN, RNA, "", ""),
        ]
    )
    _same(_assemble(two, False), _assemble(two, True))
    nop = _meta([(PROTEIN_CHAIN, PROT, UNPAIRED, ""), (RNA_CHAIN, RNA, "", "")])
    _same(_assemble(nop, False), _assemble(nop, True))
    rna_only = _meta([(RNA_CHAIN, RNA, f">q\n{RNA}\n>r1\nACGUACGA\n", "")])
    _same(_assemble(rna_only, False), _assemble(rna_only, True))


def test_paired_only_input_and_foreign_paired_file():
    # no unpaired MSA: the paired file alone (its query first) becomes the unpaired MSA
    meta = _meta([(PROTEIN_CHAIN, PROT, "", PAIRED), (RNA_CHAIN, RNA, "", "")])
    assert int(_assemble(meta, True)["prot_unpair_num_alignments"]) == 4
    # a paired file whose query does not fit the sequence: left out, as with the merge off (no raise)
    bad = _meta([(PROTEIN_CHAIN, PROT, "", ">q\nACDE\n>x\nACDF\n"), (RNA_CHAIN, RNA, "", "")])
    _same(_assemble(bad, False), _assemble(bad, True))


def test_valid_unpaired_and_foreign_paired_file():
    """A valid unpaired MSA puts the right query first in the merged text, so the paired file is checked on its own:
    a foreign file (another protein, longer or shorter, or of the same length), or one with a row of another width,
    stays out and the features equal the merge-off ones; the check passes PAIRED."""
    assert paired_msa_misfit(PROT, PAIRED) is None
    foreign = (
        f">q\n{PROT2}AAAA\n>x\n{PROT2}AAAC\n",  # longer: its rows would be truncated to the query width
        ">q\nACDEFG\n>x\nACDEFW\n",  # shorter: its rows would be zero-filled
        f">q\n{PROT2}\n>x\nMNPQRSTVWA\n",  # same width, another sequence
        f">query\n{PROT}\n>x\nACDEFGHIK\n>y\nWCDEFGHIKL\n",
    )  # the right query, one row a column short
    for p in foreign:
        assert paired_msa_misfit(PROT, p), p
        meta = _meta([(PROTEIN_CHAIN, PROT, UNPAIRED, p), (RNA_CHAIN, RNA, "", "")])
        on = _assemble(meta, True)
        _same(_assemble(meta, False), on)
        assert int(on["prot_unpair_num_alignments"]) == 3


def test_depth_cap_counts_merged_rows():
    meta = _meta([(PROTEIN_CHAIN, PROT, UNPAIRED, PAIRED), (RNA_CHAIN, RNA, "", "")])
    assert int(_assemble(meta, True, prot_depth_cap=4)["prot_unpair_num_alignments"]) == 4


def test_config_key_and_training_gate():
    assert merge_single_protein_paired_msa_enabled(SimpleNamespace()) is True  # a config without the key
    assert merge_single_protein_paired_msa_enabled(SimpleNamespace(data=SimpleNamespace())) is True
    assert (
        merge_single_protein_paired_msa_enabled(
            SimpleNamespace(data=SimpleNamespace(merge_single_protein_paired_msa=False))
        )
        is False
    )
    assert merge_single_protein_paired_msa_enabled({"data": {"merge_single_protein_paired_msa": False}}) is False
    from configs.configs_data import data_configs

    assert data_configs["merge_single_protein_paired_msa"] is True  # the repo default
    assert MSAFeaturizer(inference_mode=True, merge_single_protein_paired_msa=True).merge_single_protein_paired_msa
    assert not MSAFeaturizer(inference_mode=False, merge_single_protein_paired_msa=True).merge_single_protein_paired_msa
    from nucleo.data.pipeline.dataset import get_msa_featurizer

    for value, stage, want in (
        (None, "test", True),
        (True, "test", True),
        (False, "test", False),
        (True, "train", False),
    ):
        data = {"msa": {"enable": True, "enable_rna_msa": True, "prot": {}, "rna": {}}, "x": {"base_info": {}}}
        if value is not None:
            data["merge_single_protein_paired_msa"] = value
        assert get_msa_featurizer({"data": data}, "x", stage).merge_single_protein_paired_msa is want, (value, stage)


def test_cli_and_checkpoint_config():
    """The key parses from the command line."""
    import shlex
    from configs.configs_base import configs as configs_base
    from configs.configs_data import data_configs
    from nucleo.config import parse_configs

    cfg = lambda a="": parse_configs({**configs_base, "data": data_configs}, arg_str=a, fill_required_with_null=True)
    assert merge_single_protein_paired_msa_enabled(cfg()) is True
    assert (
        merge_single_protein_paired_msa_enabled(cfg(shlex.join(["--data.merge_single_protein_paired_msa", "false"])))
        is False
    )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
