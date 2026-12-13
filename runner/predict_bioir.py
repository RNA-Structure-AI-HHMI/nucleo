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
      [--seeds 101,102] [--frame_reuse_period 4]

The input JSON is predict_rna.py's (docs/input_json.md). --make_conditioning builds the conditioning features with
Nucleo's own code (templates, contacts and secondary structure, atom templates, distance maps; docs/conditioning.md),
and the prediction runs Nucleo's modules for them on BioIR: the RNA template module, the contact map module and the
atom-template embedding (with --atom_template_inject_mode both, also its diffusion-side term). Not supported, and refused: modifications, covalent bonds, SMILES or file ligands. No
chemical mapping head output. Each seed writes, in <dump_dir>/<name>/seed_<seed>/predictions/,
<name>_seed_<seed>_sample_<k>.cif and <name>_seed_<seed>_summary_confidence_sample_<k>.json, as predict_rna.py does.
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
    from bionemo_ir._torch.layers.transformers.pairformer import PairformerModule
    from bionemo_ir._torch.modules.protenix.atom_attention import ProtenixAtomAttentionEncoder
    from bionemo_ir._torch.modules.protenix.embedders import ProtenixInputFeatureEmbedder
    from bionemo_ir._torch.modules.protenix.template import ProtenixTemplateEmbedder
    from bionemo_ir._torch.modules.protenix.trunk import ProtenixTrunk
    from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer
    from bionemo_ir.models.protenix import Protenix
    from bionemo_ir.pipeline.models.protenix.postprocessor import PostProcessor
    from bionemo_ir.pipeline.processor.engine_proc import EngineProcessorConfig, build_processor
    from bionemo_ir.pipeline.stages.configs import WriterStageConfig
    from bionemo_ir.pipeline.stages.writer_stage import WriterUDF
    from bionemo_ir.pipeline.utils.atom import decode_atom_name_chars

    convert_template_embedder = protenix_convert.convert_template_embedder_torch
except ImportError:
    bionemo_ir = None

REPO = Path(__file__).resolve().parents[1]
BIOIR_VERSION = "0.2.2"
POLYMER_TYPES = {"rnaSequence": "rna", "dnaSequence": "dna", "proteinChain": "protein"}
MOL_TYPES = {**POLYMER_TYPES, "ligand": "ligand", "ion": "ligand"}  # the names of data.global_allowed_mol_types
# Nucleo is Protenix v1 wide (pair 128, MSA 64, 4 pair heads); BioIR's Protenix config carries v2's (256, 128, 8)
V1_WIDTHS = {"c_z": (256, 128), "c_constraint_z": (256, 128), "token_z": (256, 128), "dim_pairwise": (256, 128),
             "c_hidden_mul": (256, 128), "c_m": (128, 64), "pairwise_num_heads": (8, 4), "no_heads_pair": (8, 4)}
TOKEN_FEATURES = ("template_coords", "template_coords_mask", "rna_pred_distogram", "rna_pred_distogram_mask",
                  "rna_pred_expdist", "contact_map", "contact_map_mask")
CONDITIONING = {}  # the conditioning features of the request in flight (--make_conditioning's npz)


def set_v1_widths(config, seen=None):
    """Narrow every v2-wide field of a BioIR Protenix config, nested configs included, to Nucleo's v1 width."""
    seen = set() if seen is None else seen
    if id(config) in seen:
        return
    seen.add(id(config))
    for name in type(config).model_fields:
        value = getattr(config, name)
        if hasattr(value, "model_fields"):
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


def linear(x, w):
    return x @ w.T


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
            {k[len("pairformer_stack."):]: v for k, v in stack.items() if k.startswith("pairformer_stack.")})
        self.stack, self.dtype, self.n_blocks = host.pairformer_stack, host.pairformer_dtype, config.n_blocks
        self.use_contact, self.empty_returns_zero = use_contact, empty_returns_zero
        self.w = NucleoWeights(state, "template_embedder", [
            "linear_no_bias_s1.weight", "linear_no_bias_s2.weight", "linear_no_bias_d.weight",
            "linear_no_bias_d_wo_onehot.weight", "linear_no_bias_contact.weight", "linear_no_bias_contact_mask.weight",
            "layernorm_z.weight", "layernorm_z.bias", "final_linear_no_bias.weight"])
        self.register_buffer("lower", torch.arange(3.25, 3.25 + 1.25 * 39 - 1e-6, 1.25), persistent=False)

    def template_representatives(self, features):
        return [0]

    def slots(self, f, n):
        """Per 3D slot: its distance bins [1, n, n, 39], raw distance and pair mask [1, n, n, 1]."""
        if "template_nucleo_rna_pred_distogram" in f:
            for dgram, mask, dist in zip(f["template_nucleo_rna_pred_distogram"][0].float(),
                                         f["template_nucleo_rna_pred_distogram_mask"][0].float(),
                                         f["template_nucleo_rna_pred_expdist"][0].float()):
                m = pad_tokens(mask, n, 0, 1)[None, ..., None]
                yield pad_tokens(dgram, n, 0, 1)[None], pad_tokens(dist, n, 0, 1)[None, ..., None] * m, m
        elif "template_nucleo_template_coords" in f:
            for c, mask in zip(f["template_nucleo_template_coords"][0].float(),
                               f["template_nucleo_template_coords_mask"][0].float()):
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
        inputs = [u + linear(dgram * m, w.linear_no_bias_d_weight) + linear(d, w.linear_no_bias_d_wo_onehot_weight) * m
                  for dgram, d, m in self.slots(f, n)]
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
        self.stack.load_state_dict(protenix_convert.convert_pairformer_stack_torch(
            config, state, prefix="contact_map_module.pairformer_stack"))
        self.dtype = config.torch_dtype
        self.w = NucleoWeights(state, "contact_map_module", [
            f"{name}.{p}" for name in ("lin_contact", "ln_z_in", "lin_z_in", "lin_s1", "lin_s2", "ln_s", "ln_z_out",
                                       "final_z", "ln_s_out", "final_s") for p in ("weight", "bias")])

    def forward(self, f, s_inputs, s, z, token_mask, pair_mask):
        n, w = z.shape[-2], self.w
        ln = lambda x, name: F.layer_norm(x, (x.shape[-1],), getattr(w, f"{name}_weight"), getattr(w, f"{name}_bias"))
        mask = (pad_tokens(f["template_nucleo_contact_map_mask"], n, 1, 2) > 0).float()
        cm = pad_tokens(f["template_nucleo_contact_map"].float(), n, 1, 2) * mask
        e = torch.stack([(cm > 0).float(), (cm < 0).float(), (cm == 0).float() * mask, cm, mask], -1)
        si = s_inputs.float()
        z_in = (linear(ln(z.float(), "ln_z_in"), w.lin_z_in_weight) + linear(si, w.lin_s1_weight)[:, :, None]
                + linear(si, w.lin_s2_weight)[:, None] + linear(e, w.lin_contact_weight))
        s_out, z_out = self.stack(ln(s.float(), "ln_s").to(self.dtype), z_in.to(self.dtype), token_mask, pair_mask)
        return (linear(ln(z_out.float(), "ln_z_out"), w.final_z_weight).to(z.dtype),
                linear(ln(s_out.float(), "ln_s_out"), w.final_s_weight).to(s.dtype))


def recycle_step(self, *, s, z, s_init, z_init, s_inputs, input_feature_dict, pair_mask, token_mask, attn_metadata,
                 msa_mask_tensors, template_representatives):
    """BioIR 0.2.2's ProtenixTrunk._recycle_step, with Nucleo's contact map module between the MSA module and the
    Pairformer (nucleo/model/nucleo.py): s += ds, z += dz."""
    precomputed = PrecomputedPairMasks(*msa_mask_tensors) if msa_mask_tensors is not None else None
    z = self.linear_no_bias_z_cycle(self.layernorm_z_cycle(z.to(self.dtype)))
    z.add_(z_init)
    if template_representatives is not None:
        z.add_(self.template_embedder(input_feature_dict, z, pair_mask, template_representatives))
    z = self.msa_module(input_feature_dict, z.to(self.pair_state_dtype), s_inputs, pair_mask=pair_mask,
                        attn_metadata=attn_metadata, precomputed_masks=precomputed, sample_rows=False)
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
    index = np.array([nucleo_atom.get((t, str(a)), -1) if r else -1
                      for t, a, r in zip(token.tolist(), names, real.tolist())])
    templated = set(np.flatnonzero(slots["atom_template_mask"].sum(0) > 0))
    if templated - set(index):
        print(f"atom templates: {len(templated - set(index))} templated atoms have no BioIR atom", file=sys.stderr)
    mask = slots["atom_template_mask"][:, index] * (index >= 0)
    coords = slots["atom_template_coords"][:, index] * mask[..., None]
    device = f["ref_pos"].device
    return torch.as_tensor(coords, device=device).float(), torch.as_tensor(mask, device=device).float()


def atom_template_term(state, f, coords, mask, n_token):
    """Nucleo's atom-template embedding (Supplementary Algorithm 7; nucleo/model/modules/embedders.py), the term
    added to the token embedding: per atom an MLP of its coordinates over the T slots plus an embedding of its slot
    mask, through a ReLU, averaged over each token's atoms, projected."""
    w = lambda name: state[f"input_embedder.{name}.weight"].float().to(coords.device)
    real = f.get("atom_mask", f["ref_mask"])[0] > 0
    token = f["atom_to_token_idx"][0].long()[real]
    x, m = coords[:, real].movedim(0, 1).flatten(1), mask[:, real].T  # [N_atom, 3T], [N_atom, T]
    mlp = linear(F.relu(linear(x, w("atom_template_mlp.0"))), w("atom_template_mlp.2"))
    e = F.relu(mlp * (m.sum(-1, keepdim=True) > 0) + linear(m, w("atom_template_mask_embed")))
    # The sum over each token's atoms on the CPU: CUDA's index_add_ adds in no fixed order, and the diffusion turns its
    # last-bit differences into different structures, so a seed would not reproduce its prediction.
    token = token.cpu()
    per_token = torch.zeros(n_token, e.shape[-1]).index_add_(0, token, e.cpu()).to(coords.device)
    per_token = per_token / torch.bincount(token, minlength=n_token).clamp(min=1)[:, None].to(coords.device)
    return linear(per_token, w("atom_template_out_proj"))


def atom_template_pair_term(state, coords, mask, blocks, queries, keys):
    """Nucleo's diffusion-side atom-template term (inject mode both; nucleo/model/modules/transformer.py,
    prepare_cache), added to the diffusion atom encoder's pair representation p_lm [1, K, W, H, c]: per atom pair of a
    local window, each slot's inverse squared distance and pair mask, projected, through a ReLU, projected. The
    windows are BioIR's own (atom_windows)."""
    w = lambda name: state[f"diffusion_module.atom_attention_encoder.{name}.weight"].float().to(coords.device)
    q = to_blocks(torch.cat([coords, mask[..., None]], -1), blocks, queries)  # [T, K, W, 4]
    k = build_local_attn_metadata(queries, keys, bias_cache={}).query_to_keys(q)  # [T, K, H, 4]
    pair = q[..., :, None, 3] * k[..., None, :, 3]  # [T, K, W, H]
    invd = pair / (1 + ((q[..., :, None, :3] - k[..., None, :, :3]) ** 2).sum(-1))
    e = linear(invd.movedim(0, -1), w("atom_template_invd_proj")) + linear(
        pair.movedim(0, -1), w("atom_template_pair_mask_proj"))
    return linear(F.relu(e), w("atom_template_pair_out_proj"))[None]


def load_nucleo(checkpoint, flags, inject_mode):
    """Make BioIR build Nucleo: its weights in place of the hub's, its template module, contact map module and
    atom-template embedding attached as predict_rna.py runs them for this checkpoint's config; with inject_mode both,
    also the atom templates' diffusion-side term."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = {re.sub(r"^module\.", "", k): v for k, v in state.get("model", state).items()}
    protenix_modeling.load_weights_from_hubs = lambda name, **kw: state
    # BioIR's own template module is built and loaded, then replaced; it keeps its initial weights
    protenix_convert.convert_template_embedder_torch = lambda config, weights, prefix="": \
        ProtenixTemplateEmbedder(config).state_dict()
    contact_module = flags.get("model.contact_map_module.enable", False)
    templates_on = any(flags.get(f"data.template.enable_{m}", m == "3D") for m in ("3D", "2D", "1D", "contact"))
    use_contact = flags.get("data.template.enable_contact", False) and not contact_module  # (else the module's)
    empty_returns_zero = flags.get("model.template_embedder.empty_returns_zero", True)
    init, trunk_forward, embed = Protenix.__init__, ProtenixTrunk.forward, ProtenixInputFeatureEmbedder.forward
    prepare = ProtenixAtomAttentionEncoder.prepare_cache

    def init_nucleo(self, config, *a, **kw):
        init(self, config, *a, **kw)
        device = next(self.trunk.parameters()).device
        template_config = config.trunk_config.template_embedder_config.model_copy(
            update={"c": 128, "pairwise_num_heads": 4, "num_intermediate_factor": 4})
        self.trunk.template_embedder = NucleoTemplateEmbedder(state, template_config, use_contact,
                                                              empty_returns_zero).to(device)
        self.trunk.use_template = templates_on
        self.trunk.contact_map_module = NucleoContactMapModule(
            state, config.trunk_config.pairformer_config.model_copy(update={"num_blocks": 4})).to(device) \
            if contact_module else None

    def trunk_forward_nucleo(self, features, s_inputs, *a, **kw):
        n, si = s_inputs.shape[-2], s_inputs.float()
        if CONDITIONING.get("n_tokens", n) != n:
            raise ValueError(f"the conditioning features have {CONDITIONING['n_tokens']} tokens, the request {n}")
        token = {f"template_nucleo_{k}": torch.as_tensor(CONDITIONING[k], device=si.device)[None]
                 for k in TOKEN_FEATURES if k in CONDITIONING}
        has_input = int(CONDITIONING.get("n_templates", 0)) > 0 or "template_nucleo_contact_map" in token
        features = {k: v for k, v in features.items() if k != "template_aatype"}  # (BioIR's own template switch)
        if templates_on and (has_input or (not empty_returns_zero and n <= 4096)):  # as Nucleo's _run_tpl
            te = self.template_embedder.w
            token["template_nucleo_u"] = (linear(si, te.linear_no_bias_s1_weight)[:, None]
                                          + linear(si, te.linear_no_bias_s2_weight)[:, :, None])
            token["template_aatype"] = torch.zeros((1, 1, n), dtype=torch.long, device=si.device)
        return trunk_forward(self, {**features, **token}, s_inputs, *a, **kw)

    def embed_nucleo(self, f, *a, **kw):
        s_inputs = embed(self, f, *a, **kw)
        if "atom_template_coords" in CONDITIONING:
            CONDITIONING["bioir_atom_templates"] = bioir_atom_templates(f, CONDITIONING)
            term = atom_template_term(state, f, *CONDITIONING["bioir_atom_templates"], s_inputs.shape[-2])
            s_inputs = torch.cat([s_inputs[..., :term.shape[-1]] + term.to(s_inputs.dtype),
                                  s_inputs[..., term.shape[-1]:]], -1)
        return s_inputs

    def prepare_nucleo(self, ref_pos, *a, **kw):
        p_lm, c_l = prepare(self, ref_pos, *a, **kw)
        if self.has_coords and inject_mode == "both" and "bioir_atom_templates" in CONDITIONING:
            coords, mask = CONDITIONING["bioir_atom_templates"]
            assert coords.shape[1] == ref_pos.shape[-2], "atom templates and the request differ in atoms"
            p_lm = p_lm + atom_template_pair_term(state, coords, mask, *p_lm.shape[1:4]).to(p_lm.dtype)
        return p_lm, c_l

    Protenix.__init__, ProtenixInputFeatureEmbedder.forward = init_nucleo, embed_nucleo
    ProtenixTrunk.forward, ProtenixTrunk._recycle_step = trunk_forward_nucleo, recycle_step
    ProtenixAtomAttentionEncoder.prepare_cache = prepare_nucleo


def write_every_sample():
    """BioIR writes its top-ranked sample only; also write each of the N samples, unranked, with its scalar confidence
    scores (plddt, ptm, iptm, gpde, ranking_score), as predict_rna.py does: runner/rank_predictions.py reads them."""
    samples = []  # (FoldingOutput, scalar confidence scores) per sample of the request in flight
    post, write = PostProcessor.__call__, WriterUDF.udf_for_item

    def post_each(self, batch, output):
        samples.clear()
        for k, summary in enumerate(output["summary_confidence"]):
            coords = output["coordinate"]
            one = {**output, "coordinate": coords[:, k:k + 1] if coords.ndim == 4 else coords[k:k + 1],
                   "summary_confidence": [summary], "full_data": [output["full_data"][k]]}
            scores = {name: float(v) for name, v in summary.items()
                      if isinstance(v, (int, float)) or (torch.is_tensor(v) and v.numel() == 1)}
            samples.append((post(self, batch, one), scores))
        return post(self, batch, output)

    async def write_each(self, row):
        result = await write(self, row)
        stem = row[self.RECORD_ID_IN_BATCH_COLUMN]
        for k, (record, scores) in enumerate(samples):
            writer = self._create_writer("cif")
            writer.set_output_path(self._resolve_path(row, f"{stem}_sample_{k}", ".cif"))
            writer.write(record)
            with open(self._resolve_path(row, f"{stem}_summary_confidence_sample_{k}", ".json"), "w") as f:
                json.dump(scores, f)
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
                polymers.append(Polymer(polymer_type=POLYMER_TYPES[kind], chain_id=chains, sequence=entity["sequence"],
                                        msas=msa(entity, "unpairedMsa"),
                                        paired_msas=msa(entity, "pairedMsa") if keep_paired else None))
            elif kind == "ion" or entity["ligand"].startswith("CCD_"):
                codes = entity["ion"] if kind == "ion" else entity["ligand"][len("CCD_"):]
                polymers.append(Polymer(polymer_type="ccd_ligand", chain_id=chains, sequence=codes))
            else:
                raise ValueError(f"ligand {entity['ligand'][:40]}: only CCD ligands and ions are supported on BioIR")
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
        built = build_conditioning(ConditioningSpec.from_json(target.get("conditioning") or {}),
                                   QueryTokens.from_features(features, atom_array), atom_array,
                                   max_atom_templates=int(flags.get("max_atom_templates", 3)), unmapped="warn")
        k = int(built.get("n_templates", 0))  # (the filled template slots come first)
        built = {name: np.asarray(v)[:k] if name.startswith("template_coords") else np.asarray(v)
                 for name, v in built.items()}
        np.savez(Path(a.conditioning_dir, f"{target['name']}.npz"), **built, n_tokens=len(features["token_index"]),
                 atom_token=np.asarray(features["atom_to_token_idx"]), atom_name=np.asarray(atom_array.atom_name, str))
        print(target["name"], sorted(built))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input_json_path", required=True)
    p.add_argument("--dump_dir", help="the predictions; required unless --make_conditioning")
    p.add_argument("--checkpoint", default=str(REPO / "release_data/checkpoints/nucleo_post_casp.pt"),
                   help="a released Nucleo checkpoint; its config copy <stem>.nucleo_config.yaml is read beside it")
    p.add_argument("--conditioning_dir", help="--make_conditioning's <name>.npz per target with a `conditioning` block")
    p.add_argument("--make_conditioning", action="store_true",
                   help="nucleo env: write the conditioning features, then stop")
    p.add_argument("--seeds", default="101", help="comma-separated")
    p.add_argument("--n_sample", type=int, default=5)
    p.add_argument("--n_step", type=int, default=200)
    p.add_argument("--recycling_steps", type=int, default=9, help="BioIR's count: 9 is Nucleo's model.N_cycle 10")
    p.add_argument("--frame_reuse_period", type=int, default=0,
                   help="BioIR step reuse: in the diffusion tail, run the denoiser every Nth step only (0: every step)")
    p.add_argument("--atom_template_inject_mode", choices=("input", "both"),
                   help="atom templates in the input embedding only, or also in the diffusion atom encoder (both, as "
                        "the atom template and contacts specialist trained; docs/conditioning.md). Default: the "
                        "checkpoint's config")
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
    os.environ.setdefault("BIOIR_PROTENIX_CCD_MOLS_PATH",
                          str(REPO / "release_data/ccd_cache/components.v20240608.cif.rdkit_mol.pkl"))

    load_nucleo(a.checkpoint, flags, inject_mode)
    write_every_sample()
    config = Protenix.get_pretrained_config("protenix-v2")
    set_v1_widths(config)
    config.use_templates = config.trunk_config.use_template = False  # (load_nucleo's template module instead)
    config.use_rna_msa = True
    config.edm_sampling_config.frame_reuse_period = a.frame_reuse_period
    processor = build_processor(EngineProcessorConfig(
        model_source="protenix-v2", executor_backend=None,
        engine_kwargs={"config": config, "profile_inference": True},
        runtime_args={"recycling_steps": a.recycling_steps, "num_sampling_steps": a.n_step,
                      "diffusion_samples": a.n_sample},
        writer_stage=WriterStageConfig(output_path=a.dump_dir, format="cif")))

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
