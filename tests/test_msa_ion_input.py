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

"""An ion is a chain of the input JSON and of the atom array, so InferenceMSAFeaturizer.make_msa_feature counts it
like a ligand in the JSON MSA metadata; otherwise every later chain's metadata sits on the wrong asym_id and an RNA
after an ion gets the last MSA column repeated. Also: the featurizer rejects a token that no metadata entry maps
(index -1 would wrap around), while a known chain's token keeps its fallback to the chain's first column.
Run (on LSF, a minute): PYTHONPATH=. python -m pytest tests/test_msa_ion_input.py"""

import numpy as np
import pytest

from nucleo.data.constants import RNA_CHAIN
from nucleo.data.inference.json_parser import add_entity_atom_array
from nucleo.data.inference.json_to_feature import SampleDictToFeatures
from nucleo.data.msa.msa_featurizer import FeatureAssemblyLine, InferenceMSAFeaturizer
from nucleo.data.msa.msa_utils import map_to_standard

RNA = "GGACGAUACCGC"
MSA = f">q\n{RNA}\n>a\nGGACGAUACCGA\n>b\nUGACGAUACC-C\n"
RNA_ENTRY = {"rnaSequence": {"sequence": RNA, "count": 1, "unpairedMsa": MSA}}
ION_ENTRY = {"ion": {"ion": "MG", "count": 2}}


def features(sequences):
    job = add_entity_atom_array({"name": "t", "sequences": [dict(e) for e in sequences]})
    _, atom_array, _ = SampleDictToFeatures(job).get_feature_dict()
    return InferenceMSAFeaturizer.make_msa_feature(
        bioassembly=job["sequences"], atom_array=atom_array, use_rna_msa=True
    ), atom_array


def rna_columns(feat, cols):
    """The MSA features of the RNA's tokens: the (row, token) features and the per-token ones."""
    out = {k: np.asarray(feat[k])[:, cols] for k in ("msa", "has_deletion", "deletion_value") if k in feat}
    out.update({k: np.asarray(feat[k])[cols] for k in ("profile", "deletion_mean") if k in feat})
    return out


@pytest.mark.data("ccd")
def test_ion_before_rna_keeps_the_rna_msa_features():
    alone, _ = features([RNA_ENTRY])
    with_ion, aa = features([ION_ENTRY, RNA_ENTRY])
    n_ions = int((aa.mol_type != "rna").sum())
    assert n_ions == 2, n_ions
    a, b = rna_columns(alone, np.arange(len(RNA))), rna_columns(with_ion, np.arange(n_ions, n_ions + len(RNA)))
    assert set(a) == set(b) and "msa" in a, (sorted(a), sorted(b))
    for k in a:
        assert a[k].shape == b[k].shape and np.array_equal(a[k], b[k]), k
    assert np.asarray(with_ion["msa"]).shape[1] == n_ions + len(RNA)


@pytest.mark.data("ccd")
def test_ion_after_rna_keeps_the_rna_msa_features():
    alone, _ = features([RNA_ENTRY])
    with_ion, _ = features([RNA_ENTRY, ION_ENTRY])
    a, b = rna_columns(alone, np.arange(len(RNA))), rna_columns(with_ion, np.arange(len(RNA)))
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_unmapped_token_is_refused():
    meta = {
        0: {
            "entity_id": "1",
            "chain_id": "A",
            "sequence": RNA,
            "chain_entity_type": RNA_CHAIN,
            "unpaired_msa": MSA,
            "paired_msa": "",
        }
    }
    asym, res = np.array([0] * len(RNA) + [1]), np.array(list(range(1, len(RNA) + 1)) + [1])
    std = map_to_standard(asym, res, meta)
    assert std[-1] == -1
    with pytest.raises(ValueError, match="map to no"):
        FeatureAssemblyLine().assemble(meta, std)


def test_known_chain_falls_back_to_its_first_column():
    """A residue number beyond the chain's sequence (a non-polymer's numbering) keeps the first-column fallback."""
    meta = {0: {"sequence": "XXX"}}
    assert map_to_standard(np.array([0, 0]), np.array([1, 9]), meta).tolist() == [0, 0]
