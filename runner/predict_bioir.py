# SPDX-License-Identifier: Apache-2.0
"""Predict with a Nucleo checkpoint on BioIR (BioNeMo Inference Runtime), NVIDIA's fused-kernel inference engine.

Every released checkpoint: Nucleo post-CASP, the CASP fleet members and the specialists. Predicts in its own
environment (docs/inference.md, section 5c): `pip install bionemo-ir[all]==0.2.2`. The pin matters: Nucleo's weights
and modules attach to BioIR internals.

  # nucleo env, for targets with a `conditioning` block: its model features, <conditioning_dir>/<name>.npz
  python runner/predict_bioir.py --make_conditioning --input_json_path in.json --conditioning_dir cond \
      [--checkpoint X.pt]
  # bioir env
  python runner/predict_bioir.py --input_json_path in.json --dump_dir out [--conditioning_dir cond] [--checkpoint X.pt]
      [--seeds 101,102] [--frame_reuse_period 4] [--dump_chemmap] [--need_atom_confidence]

The input JSON is predict_rna.py's (docs/input_json.md). --make_conditioning builds the conditioning features with
Nucleo's own code (templates, contacts and secondary structure, atom templates, distance maps; docs/conditioning.md),
and the prediction runs Nucleo's modules for them on BioIR: the RNA template module, the contact map module, the
atom-template embedding (with --atom_template_inject_mode both, also its diffusion-side term), and optionally the
chemical mapping head (--dump_chemmap). Not supported, and refused: modifications, covalent bonds, and FILE_ ligands
(CCD ligands, ions, and SMILES ligands are supported). Each seed writes, in <dump_dir>/<name>/seed_<seed>/predictions/,
<name>_seed_<seed>_sample_<k>.cif and <name>_seed_<seed>_summary_confidence_sample_<k>.json (including ptm_rna), plus
optionally <name>_full_data_sample_<k>.json (--need_atom_confidence) and <name>_seed_<seed>_chemmap.npz (--dump_chemmap),
as predict_rna.py does.
"""

import argparse
import json
import os
import re
import string
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

try:  # the bioir env; --make_conditioning runs in the nucleo env, without BioIR
    import bionemo_ir
    import bionemo_ir.models.protenix.convert as protenix_convert
    import bionemo_ir.models.protenix.modeling as protenix_modeling
    from bionemo_ir._torch.attention_backend.utils import PrecomputedPairMasks
    from bionemo_ir._torch.layers.sequence_local_atom import build_local_attn_metadata, to_blocks
    from bionemo_ir._torch.layers.token_padding import pad_trunk_tokens, unpad_trunk_tokens
    from bionemo_ir._torch.layers.transformers.pairformer import PairformerModule
    from bionemo_ir._torch.modules.protenix.atom_attention import ProtenixAtomAttentionEncoder
    from bionemo_ir._torch.modules.protenix.embedders import ProtenixInputFeatureEmbedder
    from bionemo_ir._torch.modules.protenix.summary import (
        ProtenixConfidenceSummary,
        _bin_centers_on,
        logits_to_score,
    )
    from bionemo_ir._torch.modules.protenix.template import ProtenixTemplateEmbedder
    from bionemo_ir._torch.modules.protenix.trunk import ProtenixTrunk
    from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
    from bionemo_ir.models.protenix import Protenix
    from bionemo_ir.pipeline.models.protenix.const import MOL_TYPES as BIOIR_MOL_TYPES
    from bionemo_ir.pipeline.models.protenix.postprocessor import PostProcessor
    from bionemo_ir.pipeline.processor.engine_proc import EngineProcessorConfig, build_processor
    from bionemo_ir.pipeline.stages.configs import WriterStageConfig
    from bionemo_ir.pipeline.stages.writer_stage import WriterUDF
    from bionemo_ir.pipeline.utils.atom import decode_atom_name_chars, to_numpy

    convert_template_embedder = protenix_convert.convert_template_embedder_torch
except ImportError:
    bionemo_ir = None

REPO = Path(__file__).resolve().parents[1]
BIOIR_VERSION = "0.2.2"
POLYMER_TYPES = {"rnaSequence": "rna", "dnaSequence": "dna", "proteinChain": "protein"}
MOL_TYPES = {**POLYMER_TYPES, "ligand": "ligand", "ion": "ligand"}  # the names of data.global_allowed_mol_types
# Nucleo is Protenix v1 wide (pair 128, MSA 64, 4 pair heads); BioIR's Protenix config carries v2's (256, 128, 8)
V1_WIDTHS = {
    "c_z": (256, 128),
    "c_constraint_z": (256, 128),
    "token_z": (256, 128),
    "dim_pairwise": (256, 128),
    "c_hidden_mul": (256, 128),
    "c_m": (128, 64),
    "pairwise_num_heads": (8, 4),
    "no_heads_pair": (8, 4),
}
TOKEN_FEATURES = (
    "template_coords",
    "template_coords_mask",
    "rna_pred_distogram",
    "rna_pred_distogram_mask",
    "rna_pred_expdist",
    "contact_map",
    "contact_map_mask",
)
CONDITIONING = {}  # the conditioning features of the request in flight (--make_conditioning's npz)
REQUEST_STATE = {}  # per-request transient tensors (e.g. token_is_rna mask for ptm_rna)


def set_v1_widths(config, seen=None):
    """Narrow every v2-wide field of a BioIR Protenix config, nested configs included, to Nucleo's v1 width."""
    seen = set() if seen is None else seen
    if id(config) in seen:
        return
    seen.add(id(config))
    for name in type(config).model_fields:
        value = getattr(config, name)
        if hasattr(type(value), "model_fields"):
            set_v1_widths(value, seen)
        elif name in V1_WIDTHS and value == V1_WIDTHS[name][0]:
            setattr(config, name, V1_WIDTHS[name][1])


def pad_tokens(x, n, *dims):
    """Zero-pad the token dims of x to n: BioIR's trunk pads the tokens to a multiple of 8."""
    widths = [0] * (2 * x.ndim)
    for d in dims:
        widths[2 * (x.ndim - 1 - d % x.ndim) + 1] = n - x.shape[d]
    return F.pad(x, widths)


class NucleoWeights(torch.nn.Module):
    """Buffers named after Nucleo checkpoint tensors (dots as underscores), float32, for the modules below."""

    def __init__(self, state, prefix, names):
        super().__init__()
        for name in names:
            if f"{prefix}.{name}" in state:
                self.register_buffer(name.replace(".", "_"), state[f"{prefix}.{name}"].float())


def linear(x, w, b=None):
    return F.linear(x, w, b)


class Zeros(dict):
    """Nucleo's weights, with zeros for the v2-only template inputs BioIR's converter also reads (never used here)."""

    def __getitem__(self, key):
        return dict.__getitem__(self, key) if key in self else torch.zeros(1)


class NucleoTemplateEmbedder(torch.nn.Module):
    """Nucleo's RNA template module (nucleo/model/modules/rna_template.py) at prediction, on BioIR's pair-only
    Pairformer: u_ij = s1(s_inputs)_j + s2(s_inputs)_i, plus the contact map when this checkpoint reads contacts here.
    Each 3D slot (coordinates, or a distance map) adds its C1' distance in 39 bins of 1.25 A from 3.25 A and the raw
    distance to u_ij + z, through the stack and a LayerNorm; the mean over slots. With contacts but no slot, the stack
    runs once on u_ij + z. Then the final projection. With no input it returns z (the caller's z += doubles it, as the
    CASP fleet trained) or zeros (empty_returns_zero, Nucleo post-CASP)."""

    def __init__(self, state, config, use_contact, empty_returns_zero):
        super().__init__()
        host = ProtenixTemplateEmbedder(config)
        stack = convert_template_embedder(config, Zeros(state), prefix="template_embedder")
        host.pairformer_stack.load_state_dict(
            {k[len("pairformer_stack.") :]: v for k, v in stack.items() if k.startswith("pairformer_stack.")}
        )
        self.stack, self.dtype, self.n_blocks = host.pairformer_stack, host.pairformer_dtype, config.n_blocks
        self.use_contact, self.empty_returns_zero = use_contact, empty_returns_zero
        self.w = NucleoWeights(
            state,
            "template_embedder",
            [
                "linear_no_bias_s1.weight",
                "linear_no_bias_s2.weight",
                "linear_no_bias_d.weight",
                "linear_no_bias_d_wo_onehot.weight",
                "linear_no_bias_contact.weight",
                "linear_no_bias_contact_mask.weight",
                "layernorm_z.weight",
                "layernorm_z.bias",
                "final_linear_no_bias.weight",
            ],
        )
        self.register_buffer("lower", torch.arange(3.25, 3.25 + 1.25 * 39 - 1e-6, 1.25), persistent=False)

    def template_representatives(self, features):
        return [0]

    def slots(self, f, n):
        """Per 3D slot: its distance bins [1, n, n, 39], raw distance and pair mask [1, n, n, 1]."""
        if "template_nucleo_rna_pred_distogram" in f:
            for dgram, mask, dist in zip(
                f["template_nucleo_rna_pred_distogram"][0].float(),
                f["template_nucleo_rna_pred_distogram_mask"][0].float(),
                f["template_nucleo_rna_pred_expdist"][0].float(),
            ):
                m = pad_tokens(mask, n, 0, 1)[None, ..., None]
                yield pad_tokens(dgram, n, 0, 1)[None], pad_tokens(dist, n, 0, 1)[None, ..., None] * m, m
        elif "template_nucleo_template_coords" in f:
            for c, mask in zip(
                f["template_nucleo_template_coords"][0].float(),
                f["template_nucleo_template_coords_mask"][0].float(),
            ):
                c, mask = pad_tokens(c, n, 0), pad_tokens(mask, n, 0)
                m = (mask[:, None] * mask[None, :])[None, ..., None]
                d = torch.cdist(c, c)[None, ..., None] * m
                yield ((d > self.lower) & (d < self.lower + 1.25)).float(), d, m

    def forward(self, f, z, pair_mask, representatives):
        n, w = z.shape[-2], self.w
        u = pad_tokens(f["template_nucleo_u"], n, 1, 2) + z.float()
        has_contact = self.use_contact and "template_nucleo_contact_map" in f
        if has_contact:
            m = pad_tokens(f["template_nucleo_contact_map_mask"].float(), n, 1, 2)[..., None]
            cm = pad_tokens(f["template_nucleo_contact_map"].float(), n, 1, 2)[..., None] * m
            u = u + linear(cm, w.linear_no_bias_contact_weight) + linear(m, w.linear_no_bias_contact_mask_weight)
        inputs = [
            u + linear(dgram * m, w.linear_no_bias_d_weight) + linear(d, w.linear_no_bias_d_wo_onehot_weight) * m
            for dgram, d, m in self.slots(f, n)
        ]
        if not inputs and has_contact:
            inputs = [u]
        stacked = [self.stack(z=v.to(self.dtype), pair_mask=pair_mask).float() for v in inputs]
        if not stacked:
            return z.new_zeros(z.shape) if self.empty_returns_zero else z
        out = sum(F.layer_norm(v, (v.shape[-1],), w.layernorm_z_weight, w.layernorm_z_bias) for v in stacked)
        return linear(out / len(stacked), w.final_linear_no_bias_weight).to(z.dtype)


class NucleoContactMapModule(torch.nn.Module):
    """Nucleo's contact map module (nucleo/model/modules/conditioning.py) on BioIR's Pairformer: per pair
    e_ij = (in contact, far apart, in between, value, mask); its stack reads LayerNorm(s) and
    LinearNoBias(LayerNorm(z)) + the sequence terms + LinearNoBias(e_ij); returns (dz, ds)."""

    def __init__(self, state, config):
        super().__init__()
        self.stack = PairformerModule(config)
        self.stack.load_state_dict(
            protenix_convert.convert_pairformer_stack_torch(
                config, state, prefix="contact_map_module.pairformer_stack"
            )
        )
        self.dtype = config.torch_dtype
        self.w = NucleoWeights(
            state,
            "contact_map_module",
            [
                f"{name}.{p}"
                for name in (
                    "lin_contact",
                    "ln_z_in",
                    "lin_z_in",
                    "lin_s1",
                    "lin_s2",
                    "ln_s",
                    "ln_z_out",
                    "final_z",
                    "ln_s_out",
                    "final_s",
                )
                for p in ("weight", "bias")
            ],
        )

    def forward(self, f, s_inputs, s, z, token_mask, pair_mask):
        n, w = z.shape[-2], self.w
        ln = lambda x, name: F.layer_norm(x, (x.shape[-1],), getattr(w, f"{name}_weight"), getattr(w, f"{name}_bias"))
        mask = (pad_tokens(f["template_nucleo_contact_map_mask"], n, 1, 2) > 0).float()
        cm = pad_tokens(f["template_nucleo_contact_map"].float(), n, 1, 2) * mask
        e = torch.stack([(cm > 0).float(), (cm < 0).float(), (cm == 0).float() * mask, cm, mask], -1)
        si = s_inputs.float()
        z_in = (
            linear(ln(z.float(), "ln_z_in"), w.lin_z_in_weight)
            + linear(si, w.lin_s1_weight)[:, :, None]
            + linear(si, w.lin_s2_weight)[:, None]
            + linear(e, w.lin_contact_weight)
        )
        s_out, z_out = self.stack(ln(s.float(), "ln_s").to(self.dtype), z_in.to(self.dtype), token_mask, pair_mask)
        return (
            linear(ln(z_out.float(), "ln_z_out"), w.final_z_weight).to(z.dtype),
            linear(ln(s_out.float(), "ln_s_out"), w.final_s_weight).to(s.dtype),
        )


class NucleoChemicalMappingHead(torch.nn.Module):
    """Nucleo's chemical mapping head (nucleo/model/modules/head.py, Supplementary Algorithm 5) on BioIR's Pairformer.

    Reads only `s_inputs` and each sample's representative-atom coordinates (`distogram_rep_atom_mask`); returns
    1D profiles [N_sample, N_token, c_out_1D] in [0, 1] (ch0=DMS, ch1=2A3).
    """

    def __init__(self, state, pf_config, token_pad_spec):
        super().__init__()
        self.stack = PairformerModule(pf_config)
        self.stack.load_state_dict(
            protenix_convert.convert_pairformer_stack_torch(
                pf_config, state, prefix="chemical_mapping_head.pairformer_stack"
            )
        )
        self.dtype = pf_config.torch_dtype
        self.c_s = int(state["chemical_mapping_head.profile_1D_ln.weight"].shape[0])
        self.enable_token_pad = bool(getattr(pf_config, "enable_token_pad", True))
        self.token_pad_spec = token_pad_spec
        self.w = NucleoWeights(
            state,
            "chemical_mapping_head",
            [
                "linear_no_bias_s1.weight",
                "linear_no_bias_s2.weight",
                "linear_no_bias_d.weight",
                "linear_no_bias_d_wo_onehot.weight",
                "profile_1D_ln.weight",
                "profile_1D_ln.bias",
                "combiner_2D_to_1D.weight",
                "combiner_2D_to_1D.bias",
                "profile_1D_mlp.0.weight",
                "profile_1D_mlp.0.bias",
                "profile_1D_mlp.2.weight",
                "profile_1D_mlp.2.bias",
            ],
        )
        lower = torch.arange(3.25, 52.0, 1.25)
        self.register_buffer("lower_bins", lower, persistent=False)
        self.register_buffer("upper_bins", lower + 1.25, persistent=False)

    @torch.no_grad()
    def forward(self, s_inputs, coords, rep_indices, single_mask=None, pair_mask=None):
        """Predict 1D chemical mapping profiles for all samples."""
        w = self.w
        si = s_inputs.float()
        if si.ndim == 2:
            si = si.unsqueeze(0)
        n_true = si.shape[-2]
        device = si.device
        # Matches ChemicalMappingHead.forward: s1[..., None, :, :] + s2[..., None, :]
        z_base = linear(si, w.linear_no_bias_s1_weight).unsqueeze(-3) + linear(si, w.linear_no_bias_s2_weight).unsqueeze(
            -2
        )
        if single_mask is None:
            single_mask = torch.ones((1, n_true), device=device, dtype=torch.float32)
        else:
            single_mask = single_mask.to(device=device, dtype=torch.float32)
            if single_mask.ndim == 1:
                single_mask = single_mask.unsqueeze(0)
        if pair_mask is None:
            pair_mask = torch.ones((1, n_true, n_true), device=device, dtype=torch.float32)
        else:
            pair_mask = pair_mask.to(device=device, dtype=torch.float32)
            if pair_mask.ndim == 2:
                pair_mask = pair_mask.unsqueeze(0)

        s_zero = torch.zeros((1, n_true, self.c_s), device=device, dtype=torch.float32)
        preds_1d = []
        for k in range(coords.shape[0]):
            x_rep = coords[k].index_select(-2, rep_indices).float().unsqueeze(0)  # [1, N_token, 3]
            dist = torch.cdist(x_rep, x_rep)  # [1, N_token, N_token]
            d_oh = ((dist[..., None] > self.lower_bins) & (dist[..., None] < self.upper_bins)).float()
            z_in = (
                z_base
                + linear(d_oh, w.linear_no_bias_d_weight)
                + linear(dist.unsqueeze(-1), w.linear_no_bias_d_wo_onehot_weight)
            )
            s_cur, z_cur = s_zero.to(self.dtype), z_in.to(self.dtype)
            sm, pm = single_mask, pair_mask
            if self.enable_token_pad:
                padded, _, _ = pad_trunk_tokens(
                    {"s": s_cur, "z": z_cur, "mask": sm, "pair_mask": pm}, n_true, self.token_pad_spec
                )
                s_cur, z_cur = padded["s"], padded["z"]
                sm, pm = padded["mask"], padded["pair_mask"]
            s_out, z_out = self.stack(s_cur, z_cur, sm, pm)
            if self.enable_token_pad:
                s_out, z_out = unpad_trunk_tokens(s_out, z_out, n_true=n_true, kinds=("single", "pair"))
            s_out, z_out = s_out.float(), z_out.float()
            pm_f = pair_mask.float()
            z_pooled = (z_out * pm_f.unsqueeze(-1)).sum(dim=-2) / (pm_f.sum(dim=-1, keepdim=True) + 1e-6)
            s_norm = F.layer_norm(s_out, (self.c_s,), w.profile_1D_ln_weight, w.profile_1D_ln_bias)
            comb = torch.cat([s_norm, z_pooled], dim=-1)
            h = linear(comb, w.combiner_2D_to_1D_weight, w.combiner_2D_to_1D_bias)
            h = F.relu(linear(h, w.profile_1D_mlp_0_weight, w.profile_1D_mlp_0_bias))
            logits = linear(h, w.profile_1D_mlp_2_weight, w.profile_1D_mlp_2_bias)
            preds_1d.append(torch.sigmoid(logits)[0])  # [N_token, c_out_1D]
        return torch.stack(preds_1d, dim=0)  # [N_sample, N_token, c_out_1D]


def _calculate_normalization_rna(n: int) -> float:
    """US-align RNA d0 (Supplementary Algorithm 6)."""
    if n < 30:
        return 0.3 if n < 12 else 0.4 if n < 16 else 0.5 if n < 20 else 0.6 if n < 24 else 0.7
    return 0.6 * (n - 0.5) ** 0.5 - 2.5


def _calculate_ptm_rna(
    pae_prob: torch.Tensor, has_frame: torch.Tensor, rna_mask: torch.Tensor, pae_bins: tuple
) -> torch.Tensor:
    rna_idx = torch.nonzero(rna_mask, as_tuple=False).flatten()
    n_rna = int(rna_idx.numel())
    if n_rna == 0:
        return torch.zeros(pae_prob.shape[:-3], device=pae_prob.device)
    rna_frames = torch.nonzero(has_frame.index_select(0, rna_idx) != 0, as_tuple=False).flatten()
    if rna_frames.numel() == 0:
        return torch.zeros(pae_prob.shape[:-3], device=pae_prob.device)
    d0 = _calculate_normalization_rna(n_rna)
    bin_center = _bin_centers_on(pae_prob.device, torch.get_default_dtype(), *pae_bins)
    per_bin_weight = 1.0 / (1.0 + (bin_center / d0) ** 2)
    pae_rna = pae_prob.index_select(-3, rna_idx).index_select(-2, rna_idx)
    tok_ptm = (pae_rna * per_bin_weight).sum(dim=-1)
    return tok_ptm.mean(dim=-1).index_select(-1, rna_frames).max(dim=-1).values


def recycle_step(
    self,
    *,
    s,
    z,
    s_init,
    z_init,
    s_inputs,
    input_feature_dict,
    pair_mask,
    token_mask,
    attn_metadata,
    msa_mask_tensors,
    template_representatives,
):
    """BioIR 0.2.2's ProtenixTrunk._recycle_step, with Nucleo's contact map module between the MSA module and the
    Pairformer (nucleo/model/nucleo.py): s += ds, z += dz."""
    precomputed = PrecomputedPairMasks(*msa_mask_tensors) if msa_mask_tensors is not None else None
    z = self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z.to(self.dtype)))
    z.add_(z_init)
    if template_representatives is not None:
        z.add_(self.template_embedder(input_feature_dict, z, pair_mask, template_representatives))
    z = self.msa_module(
        input_feature_dict,
        z.to(self.pair_state_dtype),
        s_inputs,
        pair_mask=pair_mask,
        attn_metadata=attn_metadata,
        precomputed_masks=precomputed,
        sample_rows=False,
    )
    s = self.linear_no_bias_s(self.layernorm_s(s))
    s.add_(s_init)
    if getattr(self, "contact_map_module", None) is not None and "template_nucleo_contact_map" in input_feature_dict:
        dz, ds = self.contact_map_module(input_feature_dict, s_inputs, s, z, token_mask, pair_mask)
        z, s = z + dz, s + ds
    s_pf, z_pf = self.pairformer_stack(s.to(self.pairformer_dtype), z.to(self.pairformer_dtype), token_mask, pair_mask)
    return s_pf.to(self.dtype), z_pf.to(self.pair_state_dtype)


def bioir_atom_templates(f, slots):
    """Nucleo's atom templates on BioIR's atoms, matched by token and atom name: coordinates [T, N_atom, 3] and mask
    [T, N_atom] over all of BioIR's atoms (its padding atoms masked)."""
    real = (f.get("atom_mask", f["ref_mask"])[0] > 0).cpu()
    token = f["atom_to_token_idx"][0].long().cpu()
    names = decode_atom_name_chars(f["ref_atom_name_chars"][0].cpu(), real)
    nucleo_atom = {(int(t), str(a)): i for i, (t, a) in enumerate(zip(slots["atom_token"], slots["atom_name"]))}
    index = np.array(
        [nucleo_atom.get((t, str(a)), -1) if r else -1 for t, a, r in zip(token.tolist(), names, real.tolist())]
    )
    templated = set(np.flatnonzero(slots["atom_template_mask"].sum(0) > 0))
    if templated - set(index):
        print(f"atom templates: {len(templated - set(index))} templated atoms have no BioIR atom", file=sys.stderr)
    mask = slots["atom_template_mask"][:, index] * (index >= 0)
    coords = slots["atom_template_coords"][:, index] * mask[..., None]
    device = f["ref_pos"].device
    return torch.as_tensor(coords, device=device).float(), torch.as_tensor(mask, device=device).float()


def atom_template_term(state, f, coords, mask, n_token):
    """Nucleo's atom-template embedding (Supplementary Algorithm 7; nucleo/model/modules/embedders.py)."""
    w = lambda name: state[f"input_embedder.{name}.weight"].float().to(coords.device)
    real = f.get("atom_mask", f["ref_mask"])[0] > 0
    token = f["atom_to_token_idx"][0].long()[real]
    x, m = coords[:, real].movedim(0, 1).flatten(1), mask[:, real].T
    mlp = linear(F.relu(linear(x, w("atom_template_mlp.0"))), w("atom_template_mlp.2"))
    e = F.relu(mlp * (m.sum(-1, keepdim=True) > 0) + linear(m, w("atom_template_mask_embed")))
    # The sum over each token's atoms on the CPU: CUDA's index_add_ adds in no fixed order, and the diffusion turns its
    # last-bit differences into different structures, so a seed would not reproduce its prediction.
    token = token.cpu()
    per_token = torch.zeros(n_token, e.shape[-1]).index_add_(0, token, e.cpu()).to(coords.device)
    per_token = per_token / torch.bincount(token, minlength=n_token).clamp(min=1)[:, None].to(coords.device)
    return linear(per_token, w("atom_template_out_proj"))


def atom_template_pair_term(state, coords, mask, blocks, queries, keys):
    """Nucleo's diffusion-side atom-template term (inject mode both; nucleo/model/modules/transformer.py)."""
    w = lambda name: state[f"diffusion_module.atom_attention_encoder.{name}.weight"].float().to(coords.device)
    q = to_blocks(torch.cat([coords, mask[..., None]], -1), blocks, queries)
    k = build_local_attn_metadata(queries, keys, bias_cache={}).query_to_keys(q)
    pair = q[..., :, None, 3] * k[..., None, :, 3]
    invd = pair / (1 + ((q[..., :, None, :3] - k[..., None, :, :3]) ** 2).sum(-1))
    e = linear(invd.movedim(0, -1), w("atom_template_invd_proj")) + linear(
        pair.movedim(0, -1), w("atom_template_pair_mask_proj")
    )
    return linear(F.relu(e), w("atom_template_pair_out_proj"))[None]


def load_nucleo(checkpoint, flags, inject_mode, dump_chemmap=False):
    """Make BioIR build Nucleo: its weights in place of the hub's, its template module, contact map module,
    atom-template embedding, RNA pTM summary, and optional chemical mapping head."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {re.sub(r"^module\.", "", k): v for k, v in state.get("model", state).items()}
    protenix_modeling.load_weights_from_hubs = lambda name, **kw: state
    # BioIR's own template module is built and loaded, then replaced; it keeps its initial weights
    protenix_convert.convert_template_embedder_torch = lambda config, weights, prefix="": ProtenixTemplateEmbedder(
        config
    ).state_dict()
    contact_module = flags.get("model.contact_map_module.enable", False)
    templates_on = any(flags.get(f"data.template.enable_{m}", m == "3D") for m in ("3D", "2D", "1D", "contact"))
    use_contact = flags.get("data.template.enable_contact", False) and not contact_module  # (else the module's)
    empty_returns_zero = flags.get("model.template_embedder.empty_returns_zero", True)
    has_chemmap_weights = dump_chemmap and ("chemical_mapping_head.profile_1D_ln.weight" in state)
    if dump_chemmap and not has_chemmap_weights:
        print("Warning: --dump_chemmap requested, but checkpoint has no chemical_mapping_head weights.", file=sys.stderr)

    init = Protenix.__init__
    trunk_forward = ProtenixTrunk.forward
    embed = ProtenixInputFeatureEmbedder.forward
    prepare = ProtenixAtomAttentionEncoder.prepare_cache
    orig_streaming_conf = Protenix._streaming_confidence
    orig_summary_one = ProtenixConfidenceSummary.summary_one_sample

    def init_nucleo(self, config, *a, **kw):
        init(self, config, *a, **kw)
        device = next(self.trunk.parameters()).device
        template_config = config.trunk_config.template_embedder_config.model_copy(
            update={"c": 128, "pairwise_num_heads": 4, "num_intermediate_factor": 4}
        )
        self.trunk.template_embedder = NucleoTemplateEmbedder(
            state, template_config, use_contact, empty_returns_zero
        ).to(device)
        self.trunk.use_template = templates_on
        self.trunk.contact_map_module = (
            NucleoContactMapModule(state, config.trunk_config.pairformer_config.model_copy(update={"num_blocks": 4})).to(
                device
            )
            if contact_module
            else None
        )
        if has_chemmap_weights:
            n_cm_blocks = sum(
                1
                for k in state
                if re.match(
                    r"^chemical_mapping_head\.pairformer_stack\.blocks\.\d+\.tri_mul_out\.layer_norm_in\.weight$", k
                )
            )
            cm_pf_cfg = config.confidence_head_config.pairformer_config.model_copy(
                update={"num_blocks": n_cm_blocks or 4}
            )
            self.chemical_mapping_head = NucleoChemicalMappingHead(
                state, cm_pf_cfg, config.confidence_head_config.token_pad_spec
            ).to(device)
        else:
            self.chemical_mapping_head = None

    def trunk_forward_nucleo(self, features, s_inputs, *a, **kw):
        n, si = s_inputs.shape[-2], s_inputs.float()
        if CONDITIONING.get("n_tokens", n) != n:
            raise ValueError(f"the conditioning features have {CONDITIONING['n_tokens']} tokens, the request {n}")
        token = {
            f"template_nucleo_{k}": torch.as_tensor(CONDITIONING[k], device=si.device)[None]
            for k in TOKEN_FEATURES
            if k in CONDITIONING
        }
        has_input = int(CONDITIONING.get("n_templates", 0)) > 0 or "template_nucleo_contact_map" in token
        features = {k: v for k, v in features.items() if k != "template_aatype"}  # (BioIR's own template switch)
        if templates_on and (has_input or (not empty_returns_zero and n <= 4096)):  # as Nucleo's _run_tpl
            te = self.template_embedder.w
            token["template_nucleo_u"] = (
                linear(si, te.linear_no_bias_s1_weight)[:, None] + linear(si, te.linear_no_bias_s2_weight)[:, :, None]
            )
            token["template_aatype"] = torch.zeros((1, 1, n), dtype=torch.long, device=si.device)
        return trunk_forward(self, {**features, **token}, s_inputs, *a, **kw)

    def embed_nucleo(self, f, *a, **kw):
        s_inputs = embed(self, f, *a, **kw)
        if "atom_template_coords" in CONDITIONING:
            CONDITIONING["bioir_atom_templates"] = bioir_atom_templates(f, CONDITIONING)
            term = atom_template_term(state, f, *CONDITIONING["bioir_atom_templates"], s_inputs.shape[-2])
            s_inputs = torch.cat(
                [s_inputs[..., : term.shape[-1]] + term.to(s_inputs.dtype), s_inputs[..., term.shape[-1] :]], -1
            )
        return s_inputs

    def prepare_nucleo(self, ref_pos, *a, **kw):
        p_lm, c_l = prepare(self, ref_pos, *a, **kw)
        if self.has_coords and inject_mode == "both" and "bioir_atom_templates" in CONDITIONING:
            coords, mask = CONDITIONING["bioir_atom_templates"]
            assert coords.shape[1] == ref_pos.shape[-2], "atom templates and the request differ in atoms"
            p_lm = p_lm + atom_template_pair_term(state, coords, mask, *p_lm.shape[1:4]).to(p_lm.dtype)
        return p_lm, c_l

    def streaming_conf_nucleo(self, batch, out, held, coordinate, num_cycles, compact_output, return_full_data):
        device = coordinate.device
        rna_mol_id = BIOIR_MOL_TYPES["rna"]
        mol_types = batch.get("token_mol_types")
        if mol_types is not None:
            mt = torch.as_tensor(mol_types, device=device).reshape(-1)
            REQUEST_STATE["token_is_rna"] = mt == rna_mol_id
        else:
            REQUEST_STATE["token_is_rna"] = None

        cm_inputs = None
        if getattr(self, "chemical_mapping_head", None) is not None:
            rep_mask = batch["distogram_rep_atom_mask"]
            if rep_mask.ndim > 1:
                rep_mask = rep_mask[0]
            rep_indices = rep_mask.bool().nonzero().flatten()
            cm_inputs = (held["s_inputs"], rep_indices, batch.get("token_mask"), batch.get("pair_mask"))

        orig_streaming_conf(self, batch, out, held, coordinate, num_cycles, compact_output, return_full_data)

        if cm_inputs is not None:
            s_inputs_saved, rep_indices, tok_mask, pair_mask = cm_inputs
            out["chemmap_1d"] = (
                self.chemical_mapping_head(
                    s_inputs_saved, out["coordinate"], rep_indices, single_mask=tok_mask, pair_mask=pair_mask
                )
                .cpu()
                .numpy()
                .astype(np.float32)
            )

    def summary_one_nucleo(
        self,
        contact_probs,
        plddt_logits,
        pae_logits,
        pde_logits,
        coordinate,
        asym_id,
        has_frame,
        atom_to_token_idx,
        is_polymer,
        token_is_ligand,
        num_recycles,
        return_full_data=True,
        chain_index=None,
    ):
        summary, full = orig_summary_one(
            self,
            contact_probs,
            plddt_logits,
            pae_logits,
            pde_logits,
            coordinate,
            asym_id,
            has_frame,
            atom_to_token_idx,
            is_polymer,
            token_is_ligand,
            num_recycles,
            return_full_data=return_full_data,
            chain_index=chain_index,
        )
        rna_mask = REQUEST_STATE.get("token_is_rna")
        if rna_mask is not None:
            pae_bins = tuple(self.config.pae_bins)
            _, pae_prob = logits_to_score(pae_logits.float(), *pae_bins, return_prob=True)
            summary["ptm_rna"] = _calculate_ptm_rna(pae_prob, has_frame, rna_mask[: asym_id.shape[-1]], pae_bins)
        return summary, full

    Protenix.__init__, ProtenixInputFeatureEmbedder.forward = init_nucleo, embed_nucleo
    ProtenixTrunk.forward, ProtenixTrunk._recycle_step = trunk_forward_nucleo, recycle_step
    ProtenixAtomAttentionEncoder.prepare_cache = prepare_nucleo
    Protenix._streaming_confidence = streaming_conf_nucleo
    ProtenixConfidenceSummary.summary_one_sample = summary_one_nucleo


def write_every_sample(need_atom_confidence=False, dump_chemmap=False):
    """BioIR writes its top-ranked sample only; also write each of the N samples, unranked, with its scalar confidence
    scores (plddt, ptm_rna, ptm, iptm, gpde, ranking_score), optional full_data JSON, and optional chemmap.npz."""
    samples = []  # (FoldingOutput, scalar confidence scores, clean full_data or None)
    chemmap_box = [None]
    post, write = PostProcessor.__call__, WriterUDF.udf_for_item

    def _clean_full(full_k, n_tok, n_atom):
        out_d = {}
        for key in ("atom_plddt", "token_pair_pae", "token_pair_pde", "contact_probs"):
            if key in full_k and full_k[key] is not None:
                arr = to_numpy(full_k[key])
                if key == "atom_plddt":
                    arr = arr[:n_atom]
                elif arr.ndim == 2:
                    arr = arr[:n_tok, :n_tok]
                out_d[key] = np.round(arr.astype(np.float64), 2).tolist()
        for key in ("token_has_frame", "token_asym_id", "atom_to_token_idx"):
            if key in full_k and full_k[key] is not None:
                arr = to_numpy(full_k[key])
                arr = arr[:n_atom] if key == "atom_to_token_idx" else arr[:n_tok]
                out_d[key] = arr.astype(int).tolist()
        return out_d

    def post_each(self, batch, output):
        samples.clear()
        chemmap_box[0] = output.get("chemmap_1d") if dump_chemmap else None
        n_tok = int(to_numpy(batch["token_mask"]).sum())
        n_atom = int(to_numpy(batch["atom_mask"]).sum())
        for k, summary in enumerate(output["summary_confidence"]):
            coords = output["coordinate"]
            one = {
                **output,
                "coordinate": coords[:, k : k + 1] if coords.ndim == 4 else coords[k : k + 1],
                "summary_confidence": [summary],
                "full_data": [output["full_data"][k]],
            }
            scores = {
                name: float(v)
                for name, v in summary.items()
                if isinstance(v, (int, float)) or (torch.is_tensor(v) and v.numel() == 1)
            }
            full_clean = _clean_full(output["full_data"][k], n_tok, n_atom) if need_atom_confidence else None
            samples.append((post(self, batch, one), scores, full_clean))
        return post(self, batch, output)

    async def write_each(self, row):
        result = await write(self, row)
        stem = row[self.RECORD_ID_IN_BATCH_COLUMN]
        # stem is "<name>/seed_<seed>/predictions/<name>_seed_<seed>"
        name_prefix = re.sub(r"_seed_\d+$", "", stem)
        for k, (record, scores, full_clean) in enumerate(samples):
            writer = self._create_writer("cif")
            writer.set_output_path(self._resolve_path(row, f"{stem}_sample_{k}", ".cif"))
            writer.write(record)
            with open(self._resolve_path(row, f"{stem}_summary_confidence_sample_{k}", ".json"), "w") as f:
                json.dump(scores, f)
            if full_clean is not None:
                with open(self._resolve_path(row, f"{name_prefix}_full_data_sample_{k}", ".json"), "w") as f:
                    json.dump(full_clean, f)
        if chemmap_box[0] is not None:
            cm_path = self._resolve_path(row, f"{stem}_chemmap", ".npz")
            np.savez_compressed(cm_path, chemmap_1d=chemmap_box[0])
        return result

    PostProcessor.__call__, WriterUDF.udf_for_item = post_each, write_each


def chain_letters():
    yield from string.ascii_uppercase
    yield from (a + b for a in string.ascii_uppercase for b in string.ascii_uppercase)


def allowed_sequences(target, flags):
    """The target's entities of the checkpoint's allowed molecule types (data.global_allowed_mol_types)."""
    allowed = flags.get("data.global_allowed_mol_types") or list(MOL_TYPES.values())
    return [item for item in target["sequences"] if MOL_TYPES[next(iter(item))] in allowed]


def to_request(target, base, input_id, flags):
    """A Nucleo input target as a BioIR request, under the checkpoint's data settings: the allowed molecule types,
    identical chains split into entities or not, a lone protein's paired MSA merged or dropped. MSA files are
    inlined (a path is relative to the input JSON's folder)."""
    if target.get("covalent_bonds"):
        raise ValueError("covalent_bonds are not supported on BioIR; use predict_rna.py")
    entities = [next(iter(item.items())) for item in allowed_sequences(target, flags)]
    proteins = {e["sequence"] for kind, e in entities if kind == "proteinChain"}
    keep_paired = len(proteins) > 1 or flags.get("data.merge_single_protein_paired_msa", True)
    split = flags.get("data.split_identical_entities", True)

    def msa(entity, key):
        text = entity.get(key) or (Path(base, entity[key + "Path"]).read_text() if entity.get(key + "Path") else None)
        return [MSARecord(content=text)] if text else None

    letters, polymers = chain_letters(), []
    for kind, entity in entities:
        if entity.get("modifications"):
            raise ValueError("modifications are not supported on BioIR; use predict_rna.py")
        count = int(entity["count"])
        for chains in ([[next(letters)] for _ in range(count)] if split else [[next(letters) for _ in range(count)]]):
            if kind in POLYMER_TYPES:
                polymers.append(
                    Polymer(
                        polymer_type=POLYMER_TYPES[kind],
                        chain_id=chains,
                        sequence=entity["sequence"],
                        msas=msa(entity, "unpairedMsa"),
                        paired_msas=msa(entity, "pairedMsa") if keep_paired else None,
                    )
                )
            elif kind == "ion" or entity["ligand"].startswith("CCD_"):
                codes = entity["ion"] if kind == "ion" else entity["ligand"][len("CCD_") :]
                polymers.append(Polymer(polymer_type="ccd_ligand", chain_id=chains, sequence=codes))
            elif not entity["ligand"].startswith("FILE_"):
                polymers.append(Polymer(polymer_type="smiles_ligand", chain_id=chains, sequence=entity["ligand"]))
            else:
                raise ValueError(f"ligand {entity['ligand'][:40]}: FILE_ ligands are not supported on BioIR")
    return InputRequest(input_id=input_id, polymers=polymers)


def make_conditioning(a, flags):
    """Each target's conditioning features, <conditioning_dir>/<name>.npz: what Nucleo's builder returns
    (nucleo/data/conditioning/build.py), the token count, and each atom's token and name for the atom templates; on
    the tokens of predict_bioir.py's request (the checkpoint's allowed molecule types, one chain per copy)."""
    from nucleo.data.conditioning.build import build_conditioning
    from nucleo.data.conditioning.spec import ConditioningSpec
    from nucleo.data.conditioning.tokens import QueryTokens
    from nucleo.data.inference.entity_split import expand_polymer_counts
    from nucleo.data.inference.json_to_feature import SampleDictToFeatures

    Path(a.conditioning_dir).mkdir(parents=True, exist_ok=True)
    for target in json.loads(Path(a.input_json_path).read_text()):
        sample = expand_polymer_counts({**target, "sequences": allowed_sequences(target, flags)})
        features, atom_array, _ = SampleDictToFeatures(sample).get_feature_dict()
        built = build_conditioning(
            ConditioningSpec.from_json(target.get("conditioning") or {}),
            QueryTokens.from_features(features, atom_array),
            atom_array,
            max_atom_templates=int(flags.get("max_atom_templates", 3)),
            unmapped="warn",
        )
        k = int(built.get("n_templates", 0))  # (the filled template slots come first)
        built = {
            name: np.asarray(v)[:k] if name.startswith("template_coords") else np.asarray(v)
            for name, v in built.items()
        }
        np.savez(
            Path(a.conditioning_dir, f"{target['name']}.npz"),
            **built,
            n_tokens=len(features["token_index"]),
            atom_token=np.asarray(features["atom_to_token_idx"]),
            atom_name=np.asarray(atom_array.atom_name, str),
        )
        print(target["name"], sorted(built))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_json_path", required=True)
    p.add_argument("--dump_dir", help="the predictions; required unless --make_conditioning")
    p.add_argument(
        "--checkpoint",
        default=str(REPO / "release_data/checkpoints/nucleo_post_casp.pt"),
        help="a released Nucleo checkpoint; its config copy <stem>.nucleo_config.yaml is read beside it",
    )
    p.add_argument("--conditioning_dir", help="--make_conditioning's <name>.npz per target with a `conditioning` block")
    p.add_argument(
        "--make_conditioning", action="store_true", help="nucleo env: write the conditioning features, then stop"
    )
    p.add_argument("--seeds", default="101", help="comma-separated")
    p.add_argument("--n_sample", type=int, default=5)
    p.add_argument("--n_step", type=int, default=200)
    p.add_argument("--recycling_steps", type=int, default=9, help="BioIR's count: 9 is Nucleo's model.N_cycle 10")
    p.add_argument(
        "--frame_reuse_period",
        type=int,
        default=0,
        help="BioIR step reuse: in the diffusion tail, run the denoiser every Nth step only (0: every step)",
    )
    p.add_argument(
        "--atom_template_inject_mode",
        choices=("input", "both"),
        help="atom templates in the input embedding only, or also in the diffusion atom encoder (both, as "
        "the atom template and contacts specialist trained; docs/conditioning.md). Default: the "
        "checkpoint's config",
    )
    p.add_argument(
        "--dump_chemmap",
        action="store_true",
        help="run Nucleo's chemical mapping head and write <name>_seed_<seed>_chemmap.npz",
    )
    p.add_argument(
        "--need_atom_confidence",
        action="store_true",
        help="write <name>_full_data_sample_<k>.json (token_pair_pae, token_asym_id, atom_plddt)",
    )
    a = p.parse_args()
    flags = yaml.safe_load(Path(a.checkpoint).with_suffix(".nucleo_config.yaml").read_text())["flags"]
    inject_mode = a.atom_template_inject_mode or flags.get("data.template.atom_template_inject_mode", "input")
    if a.make_conditioning:
        if not a.conditioning_dir:
            p.error("--make_conditioning needs --conditioning_dir")
        return make_conditioning(a, flags)
    if not a.dump_dir:
        p.error("--dump_dir is required")
    if getattr(bionemo_ir, "__version__", None) != BIOIR_VERSION:
        sys.exit(f"this runner needs bionemo-ir {BIOIR_VERSION} (pip install 'bionemo-ir[all]=={BIOIR_VERSION}')")
    # The chemical component conformers Nucleo itself reads, not those of BioIR's Protenix v2
    os.environ.setdefault(
        "BIOIR_PROTENIX_CCD_MOLS_PATH", str(REPO / "release_data/ccd_cache/components.v20240608.cif.rdkit_mol.pkl")
    )

    load_nucleo(a.checkpoint, flags, inject_mode, dump_chemmap=a.dump_chemmap)
    write_every_sample(need_atom_confidence=a.need_atom_confidence, dump_chemmap=a.dump_chemmap)
    config = Protenix.get_pretrained_config("protenix-v2")
    set_v1_widths(config)
    config.use_templates = config.trunk_config.use_template = False  # (load_nucleo's template module instead)
    config.use_rna_msa = True
    config.edm_sampling_config.frame_reuse_period = a.frame_reuse_period
    processor = build_processor(
        EngineProcessorConfig(
            model_source="protenix-v2",
            executor_backend=None,
            engine_kwargs={"config": config, "profile_inference": True},
            runtime_args={
                "recycling_steps": a.recycling_steps,
                "num_sampling_steps": a.n_step,
                "diffusion_samples": a.n_sample,
            },
            writer_stage=WriterStageConfig(output_path=a.dump_dir, format="cif"),
        )
    )

    base, seeds = Path(a.input_json_path).resolve().parent, [int(s) for s in a.seeds.split(",")]
    for target in json.loads(Path(a.input_json_path).read_text()):
        name = target["name"]
        try:
            requests = {seed: to_request(target, base, f"{name}_seed_{seed}", flags) for seed in seeds}
            CONDITIONING.clear()
            if target.get("conditioning"):
                if not a.conditioning_dir:
                    raise ValueError("it has a `conditioning` block: run --make_conditioning, pass --conditioning_dir")
                CONDITIONING.update(np.load(Path(a.conditioning_dir, f"{name}.npz")))
        except (ValueError, OSError) as e:
            print(f"{name}: skipped, {e}", file=sys.stderr)
            continue
        for seed, request in requests.items():
            stem = f"{name}/seed_{seed}/predictions/{name}_seed_{seed}"
            [row] = processor([{"record": request, "__record_id": stem, "random_seed": seed}])
            error = (row.get("__inference_error__") or {}).get("error_msg")
            if error:
                print(f"{name} seed {seed}: failed, {error}", file=sys.stderr)
            else:
                print(f"{name} seed {seed}: {row.get('model_inference_time')} s model time", flush=True)


if __name__ == "__main__":
    main()
