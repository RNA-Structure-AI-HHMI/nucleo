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

"""A free amino-acid ligand (CCD_TRP, CCD_ARG) in a predict_rna input JSON is a ligand, tokenized per atom, as in
training (mmCIF _entity_poly lists polymers only). Typed from the CCD ("protein" for TRP / ARG), the ligand would
become one protein-residue token (an RNA with a free tryptophan: 26 tokens instead of 40). A nucleotide ligand (GTP)
and the RNA chain keep their types.
Run (on LSF, a minute): PYTHONPATH=. python -m pytest tests/test_free_ligand_tokens.py"""

import pytest

from nucleo.data.inference.json_parser import add_entity_atom_array
from nucleo.data.inference.json_to_feature import SampleDictToFeatures

RNA = "GGACGAUACCGCAGCGUAUCC"


def build(ligand):
    job = {
        "name": "t",
        "sequences": [{"rnaSequence": {"sequence": RNA, "count": 1}}, {"ligand": {"ligand": ligand, "count": 1}}],
    }
    feat, atom_array, token_array = SampleDictToFeatures(add_entity_atom_array(job)).get_feature_dict()
    return atom_array, token_array


def check(code):
    aa, ta = build(code)
    lig = aa.res_name == code[4:]
    heavy = int((lig & (aa.element != "H")).sum())
    assert set(aa.mol_type[lig]) == {"ligand"}, (code, set(aa.mol_type[lig]))
    assert set(aa.mol_type[~lig]) == {"rna"}, (code, set(aa.mol_type[~lig]))
    assert len(ta) == len(RNA) + heavy, (code, len(ta), len(RNA), heavy)
    print(f"PASS {code}: ligand mol_type, {len(ta)} tokens = {len(RNA)} RNA + {heavy} ligand atoms")


@pytest.mark.data("ccd")
def test_trp_is_ligand():
    check("CCD_TRP")


@pytest.mark.data("ccd")
def test_arg_is_ligand():
    check("CCD_ARG")


@pytest.mark.data("ccd")
def test_gtp_is_ligand():
    check("CCD_GTP")


if __name__ == "__main__":
    for code in ("CCD_TRP", "CCD_ARG", "CCD_GTP"):
        check(code)
    print("ALL PASS")
