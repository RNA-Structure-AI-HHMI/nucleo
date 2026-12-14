# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for runner/predict_bioir.py (run in either the nucleo or bioir env)."""

from typing import Any

import pytest
import torch

import runner.predict_bioir as pb


class _StubMSARecord(dict):
    def __init__(self, content: str | None = None, path: str | None = None, format: str = "a3m"):
        super().__init__(content=content, path=path, format=format)


class _StubPolymer(dict):
    def __init__(
        self,
        polymer_type: str,
        chain_id: list[str],
        sequence: str,
        msas: Any = None,
        paired_msas: Any = None,
    ):
        super().__init__(
            polymer_type=polymer_type,
            chain_id=chain_id,
            sequence=sequence,
            msas=msas,
            paired_msas=paired_msas,
        )


class _StubInputRequest(dict):
    def __init__(self, input_id: str, polymers: list[_StubPolymer]):
        super().__init__(input_id=input_id, polymers=polymers)


@pytest.fixture
def patched_schemas(monkeypatch):
    if pb.bionemo_ir is None:
        monkeypatch.setattr(pb, "MSARecord", _StubMSARecord, raising=False)
        monkeypatch.setattr(pb, "Polymer", _StubPolymer, raising=False)
        monkeypatch.setattr(pb, "InputRequest", _StubInputRequest, raising=False)


def _dummy_template_state(c_z: int = 8, c_s_inputs: int = 6) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    return {
        "template_embedder.linear_no_bias_s1.weight": torch.randn(c_z, c_s_inputs, generator=g),
        "template_embedder.linear_no_bias_s2.weight": torch.randn(c_z, c_s_inputs, generator=g),
        "template_embedder.linear_no_bias_d.weight": torch.randn(c_z, 39, generator=g),
        "template_embedder.linear_no_bias_d_wo_onehot.weight": torch.randn(c_z, 1, generator=g),
        "template_embedder.linear_no_bias_contact.weight": torch.randn(c_z, 1, generator=g),
        "template_embedder.linear_no_bias_contact_mask.weight": torch.randn(c_z, 1, generator=g),
        "template_embedder.layernorm_z.weight": torch.ones(c_z),
        "template_embedder.layernorm_z.bias": torch.zeros(c_z),
        "template_embedder.final_linear_no_bias.weight": torch.eye(c_z),
    }


class _CountingStack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, z, pair_mask=None):
        self.calls += 1
        return z * 2.0


def test_safe_path_name():
    assert pb.safe_path_name("9EBP") == "9EBP"
    assert pb.safe_path_name("RF00029:Group_II/60570-60649") == "RF00029:Group_II_60570-60649"
    assert pb.safe_path_name("a/b/c") == "a_b_c"


def test_allowed_sequences_molecule_filtering():
    target = {
        "name": "complex",
        "sequences": [
            {"rnaSequence": {"sequence": "GGGCCC", "count": 1}},
            {"proteinChain": {"sequence": "MKT", "count": 1}},
            {"dnaSequence": {"sequence": "ACGT", "count": 1}},
            {"ligand": {"ligand": "CCD_LUM", "count": 1}},
        ],
    }
    rna_only = pb.allowed_sequences(target, {"data.global_allowed_mol_types": ["rna"]})
    assert len(rna_only) == 1
    assert "rnaSequence" in rna_only[0]

    all_mols = pb.allowed_sequences(target, {"data.global_allowed_mol_types": []})
    assert len(all_mols) == 4


def test_to_request_refusals(patched_schemas, tmp_path):
    base_seq = [{"rnaSequence": {"sequence": "GGGCCC", "count": 1}}]

    with pytest.raises(ValueError, match="atom_template_cif"):
        pb.to_request(
            {"name": "t", "sequences": base_seq, "conditioning": {"atom_template_cif": "motif.cif"}},
            tmp_path,
            "t_seed_1",
            {},
        )

    with pytest.raises(ValueError, match="covalent_bonds"):
        pb.to_request(
            {"name": "t", "sequences": base_seq, "covalent_bonds": [{"a": 1}]},
            tmp_path,
            "t_seed_1",
            {},
        )

    with pytest.raises(ValueError, match="modifications"):
        pb.to_request(
            {
                "name": "t",
                "sequences": [{"rnaSequence": {"sequence": "GGGCCC", "count": 1, "modifications": [{"pos": 1}]}}],
            },
            tmp_path,
            "t_seed_1",
            {},
        )

    with pytest.raises(ValueError, match="FILE_"):
        pb.to_request(
            {"name": "t", "sequences": base_seq + [{"ligand": {"ligand": "FILE_lig.sdf", "count": 1}}]},
            tmp_path,
            "t_seed_1",
            {},
        )


def test_to_request_ligands_msa_and_entity_split(patched_schemas, tmp_path):
    target = {
        "name": "mix",
        "sequences": [
            {"rnaSequence": {"sequence": "GGGCCC", "count": 2, "unpairedMsa": ">q\nGGGCCC\n"}},
            {"ligand": {"ligand": "CCD_LUM", "count": 1}},
            {"ligand": {"ligand": "CCO", "count": 1}},
            {"ion": {"ion": "MG", "count": 1}},
        ],
    }

    req_split = pb.to_request(target, tmp_path, "mix_101", {"data.split_identical_entities": True})
    assert [(p["polymer_type"], list(p["chain_id"]), p["sequence"]) for p in req_split["polymers"]] == [
        ("rna", ["A"], "GGGCCC"),
        ("rna", ["B"], "GGGCCC"),
        ("ccd_ligand", ["C"], "LUM"),
        ("smiles_ligand", ["D"], "CCO"),
        ("ccd_ligand", ["E"], "MG"),
    ]
    assert req_split["polymers"][0]["msas"] is not None

    req_grouped = pb.to_request(
        target, tmp_path, "mix_101", {"data.split_identical_entities": False, "data.msa.enable": False}
    )
    assert list(req_grouped["polymers"][0]["chain_id"]) == ["A", "B"]
    assert req_grouped["polymers"][0]["msas"] is None

    # CLI override --use_msa true re-enables MSAs even when checkpoint config pins data.msa.enable false
    req_override = pb.to_request(target, tmp_path, "mix_101", {"data.msa.enable": False}, use_msa=True)
    assert req_override["polymers"][0]["msas"] is not None


def test_enable_3d_gate_in_template_embedder():
    c_z, n = 8, 4
    state = _dummy_template_state(c_z=c_z)
    z = torch.ones(1, n, n, c_z)
    u = torch.full((1, n, n, c_z), 0.25)
    pair_mask = torch.ones(1, n, n)
    coords = torch.arange(n * 3, dtype=torch.float32).reshape(1, 1, n, 3) * 4.0
    coords_mask = torch.ones(1, 1, n)
    contact = torch.zeros(1, n, n)
    contact[0, 0, 3] = contact[0, 3, 0] = 1.0
    contact_mask = (contact != 0).float()

    f_with_3d = {
        "template_nucleo_u": u,
        "template_nucleo_template_coords": coords,
        "template_nucleo_template_coords_mask": coords_mask,
        "template_nucleo_contact_map": contact,
        "template_nucleo_contact_map_mask": contact_mask,
    }
    f_contacts_only = {
        "template_nucleo_u": u,
        "template_nucleo_contact_map": contact,
        "template_nucleo_contact_map_mask": contact_mask,
    }

    # Specialist-like config: enable_3D=False, enable_contact=True -> 3D template coords must be ignored
    stack_off_a = _CountingStack()
    emb_off_a = pb.NucleoTemplateEmbedder(state, None, use_3d=False, use_contact=True, empty_returns_zero=False, stack=stack_off_a)
    out_with_3d = emb_off_a(f_with_3d, z, pair_mask, [0])

    stack_off_b = _CountingStack()
    emb_off_b = pb.NucleoTemplateEmbedder(state, None, use_3d=False, use_contact=True, empty_returns_zero=False, stack=stack_off_b)
    out_contacts_only = emb_off_b(f_contacts_only, z, pair_mask, [0])

    assert stack_off_a.calls == 1
    assert torch.allclose(out_with_3d, out_contacts_only)

    # With enable_3D=True, 3D slots are used and shift the output
    stack_on = _CountingStack()
    emb_on = pb.NucleoTemplateEmbedder(state, None, use_3d=True, use_contact=True, empty_returns_zero=False, stack=stack_on)
    out_enabled = emb_on(f_with_3d, z, pair_mask, [0])
    assert stack_on.calls == 1
    assert not torch.allclose(out_enabled, out_contacts_only)

    # With both off: empty_returns_zero True -> zeros; False -> z
    emb_zero = pb.NucleoTemplateEmbedder(state, None, use_3d=False, use_contact=False, empty_returns_zero=True, stack=_CountingStack())
    assert torch.equal(emb_zero(f_with_3d, z, pair_mask, [0]), torch.zeros_like(z))

    emb_legacy = pb.NucleoTemplateEmbedder(state, None, use_3d=False, use_contact=False, empty_returns_zero=False, stack=_CountingStack())
    assert torch.equal(emb_legacy(f_with_3d, z, pair_mask, [0]), z)


def test_resolve_conditioning_switches():
    # Contact specialist config: enable_3D=False, enable_contact=True, no contact_map_module
    spec_flags = {
        "data.msa.enable": False,
        "data.template.enable_3D": False,
        "data.template.enable_contact": True,
        "model.contact_map_module.enable": False,
        "model.template_embedder.empty_returns_zero": False,
    }
    sw = pb.resolve_conditioning_switches(spec_flags)
    assert sw["use_msa"] is False
    assert sw["use_3d"] is False
    assert sw["use_template_contact"] is True
    assert sw["templates_on"] is True

    sw_over = pb.resolve_conditioning_switches(spec_flags, use_msa=True, enable_3d=True, enable_contact=False)
    assert sw_over["use_msa"] is True
    assert sw_over["use_3d"] is True
    assert sw_over["use_template_contact"] is False


def test_validate_frame_reuse():
    pb.validate_frame_reuse(0, 200)
    pb.validate_frame_reuse(0, 50)
    for steps in (100, 150, 200, 400):
        pb.validate_frame_reuse(4, steps)
    with pytest.raises(ValueError):
        pb.validate_frame_reuse(2, 200)
    with pytest.raises(ValueError):
        pb.validate_frame_reuse(4, 50)


def test_ptm_rna_matches_nucleo_sample_confidence():
    sc = pytest.importorskip("nucleo.model.sample_confidence")
    g = torch.Generator().manual_seed(42)
    n_tok = 40
    pae_logits = torch.randn(n_tok, n_tok, 64, generator=g)
    pae_prob = torch.softmax(pae_logits, dim=-1)
    has_frame = torch.ones(n_tok, dtype=torch.bool)
    has_frame[35:] = False  # 5 ligand tokens without frames
    rna_mask = torch.zeros(n_tok, dtype=torch.bool)
    rna_mask[:25] = True  # 25 RNA tokens, 10 protein tokens, 5 ligand tokens

    ref = sc.calculate_ptm(pae_prob, has_frame=has_frame, min_bin=0.0, max_bin=32.0, no_bins=64, token_mask=rna_mask, d0="rna")
    got = pb._calculate_ptm_rna(pae_prob, has_frame, rna_mask, (0.0, 32.0, 64))
    assert torch.allclose(got, ref, atol=1e-6)
