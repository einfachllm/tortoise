#!/usr/bin/env python3
"""Golden reference dump for Muse Glimmer 1.5 (text model) from the NVFP4 checkpoint.

Runs the Hugging Face reference modules (transformers `muse_glimmer`) one decoder layer
at a time: each layer's NVFP4 weights are dequantized to BF16 on the GPU, the layer runs,
and it is freed. Peak memory is one layer plus lm_head, not the full 60 GB BF16 model.

Because the engine and this script use the *same* quantized weights, any mismatch is a
bug, not quantization error.

Default is W4A16 (BF16 activations everywhere). `--act-quant` additionally fake-quantizes
the MLP inputs to NVFP4 with the checkpoint's `input_scale` (approximates the W4A4 path).

Usage:
  ~/.venv-benchy/bin/python tools/muse_golden.py \
      --model-dir ~/models/models/meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
      --prompt "The capital of France is" --out /tmp/muse_golden.safetensors
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerRMSNorm,
    MuseGlimmerTextDecoderLayer,
    MuseGlimmerTextRotaryEmbedding,
)

E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
)


class Ckpt:
    def __init__(self, model_dir: Path, dev: torch.device):
        self.dir = model_dir
        self.dev = dev
        self.map = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.handles = {}

    def _h(self, name):
        f = self.map[name]
        if f not in self.handles:
            self.handles[f] = safe_open(str(self.dir / f), "pt", device="cpu")
        return self.handles[f]

    def has(self, name):
        return name in self.map

    def get(self, name):
        return self._h(name).get_tensor(name)

    def rows(self, name, idx):
        """Slice rows of a 2-D tensor without loading all of it."""
        sl = self._h(name).get_slice(name)
        return torch.stack([sl[int(i) : int(i) + 1][0] for i in idx])

    def linear(self, prefix, rows=None):
        """Dequantize an NVFP4 (or BF16) linear weight to BF16 on the GPU."""
        if not self.has(prefix + ".weight_scale"):
            w = self.get(prefix + ".weight") if rows is None else self.rows(prefix + ".weight", rows)
            return w.to(self.dev, torch.bfloat16)
        get = (lambda n: self.get(n)) if rows is None else (lambda n: self.rows(n, rows))
        packed = get(prefix + ".weight").to(self.dev)  # u8 [N, K/2], low nibble = even column
        scale = get(prefix + ".weight_scale").to(self.dev).float()  # e4m3 [N, K/16]
        scale2 = self.get(prefix + ".weight_scale_2").float().reshape(()).to(self.dev)
        lut = E2M1.to(self.dev)
        q = torch.stack([lut[(packed & 0x0F).long()], lut[(packed >> 4).long()]], dim=-1)
        n = packed.shape[0]
        w = q.reshape(n, -1, 16) * (scale[..., None] * scale2)
        return w.reshape(n, -1).to(torch.bfloat16)


def fake_quant_nvfp4(x: torch.Tensor, input_scale: torch.Tensor) -> torch.Tensor:
    """ModelOpt-style dynamic NVFP4 activation fake-quant (per-16 block, FP8 block scale)."""
    shape = x.shape
    xf = x.float().reshape(-1, 16)
    gs = input_scale.float().reshape(())
    amax = xf.abs().amax(-1, keepdim=True)
    bs = (amax / 6.0 / gs).clamp(max=448.0).to(torch.float8_e4m3fn).float() * gs
    bs = torch.where(bs == 0, torch.ones_like(bs), bs)
    v = (xf / bs).clamp(-6, 6)
    lut = E2M1[:8].to(x.device)
    idx = (v.abs()[..., None] - lut).abs().argmin(-1)
    return (torch.sign(v) * lut[idx] * bs).reshape(shape).to(x.dtype)


def build_masks(T: int, window: int, dev):
    i = torch.arange(T, device=dev)
    causal = i[None, :] <= i[:, None]
    sliding = causal & (i[:, None] - i[None, :] < window)
    return causal[None, None], sliding[None, None]


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--repeat", type=int, default=1, help="repeat prompt N times (test sliding window > 2048)")
    ap.add_argument("--no-bos", action="store_true")
    ap.add_argument("--layers", type=int, default=0, help="run only first N layers (0 = all)")
    ap.add_argument("--save-last", type=int, default=0, help="save only last N positions (0 = all if T<=512 else 64)")
    ap.add_argument("--act-quant", action="store_true", help="fake-quant MLP inputs to NVFP4")
    ap.add_argument("--out", type=Path, default=Path("muse_golden.safetensors"))
    args = ap.parse_args()

    dev = torch.device("cuda")
    cfg = MuseGlimmerConfig.from_pretrained(args.model_dir).text_config
    cfg._attn_implementation = "sdpa"
    ck = Ckpt(args.model_dir, dev)
    tok = AutoTokenizer.from_pretrained(args.model_dir)

    ids = tok(args.prompt * args.repeat, add_special_tokens=False)["input_ids"]
    if not args.no_bos:
        ids = [cfg.bos_token_id] + ids
    T = len(ids)
    n_layers = args.layers or cfg.num_hidden_layers
    keep = args.save_last or (T if T <= 512 else 64)
    sl = slice(T - keep, T)
    print(f"T={T} layers={n_layers} save_last={keep} act_quant={args.act_quant}")

    out = {"input_ids": torch.tensor(ids, dtype=torch.int64)}

    # Embedding: dequant only the needed rows, then weightless RMSNorm (no sqrt(hidden) scaling).
    emb = ck.linear("model.language_model.embed_tokens", rows=ids)
    out["embed_raw"] = emb[sl].float().cpu()
    x = MuseGlimmerRMSNorm(eps=cfg.rms_norm_eps, with_scale=False)(emb)[None]  # [1, T, H]
    out["embed"] = x[0, sl].float().cpu()

    pos = torch.arange(T, device=dev)[None]
    rope = MuseGlimmerTextRotaryEmbedding(cfg).to(dev)
    cos_sin = rope(x, pos)
    full_mask, slide_mask = build_masks(T, cfg.sliding_window, dev)

    for li in range(n_layers):
        t0 = time.time()
        p = f"model.language_model.layers.{li}"
        sd = {}
        for m in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"):
            sd[f"self_attn.{m}.weight"] = ck.linear(f"{p}.self_attn.{m}")
        for m in ("gate_proj", "up_proj", "down_proj"):
            sd[f"mlp.{m}.weight"] = ck.linear(f"{p}.mlp.{m}")
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            sd[f"{n}.weight"] = ck.get(f"{p}.{n}.weight").to(dev)
        with torch.device("meta"):
            layer = MuseGlimmerTextDecoderLayer(cfg, li)
        layer.load_state_dict(sd, assign=True, strict=True)
        layer = layer.to(dev).eval()

        if args.act_quant:
            mlp = layer.mlp
            s_gu = ck.get(f"{p}.mlp.gate_proj.input_scale").to(dev)
            s_dn = ck.get(f"{p}.mlp.down_proj.input_scale").to(dev)
            mlp.forward = lambda h, mlp=mlp, s_gu=s_gu, s_dn=s_dn: mlp.down_proj(
                fake_quant_nvfp4(mlp.act_fn(mlp.gate_proj(fake_quant_nvfp4(h, s_gu))) * mlp.up_proj(fake_quant_nvfp4(h, s_gu)), s_dn)
            )

        # Intermediates for the first sliding layer and the first NoPE/global layer.
        hooks = []
        if li in (0, 3):
            def save(name):
                def fn(_m, _i, o):
                    o = o[0] if isinstance(o, tuple) else o
                    out[f"layer{li}.{name}"] = o[0, sl].float().cpu()
                return fn
            hooks.append(layer.self_attn.register_forward_hook(save("attn_out")))
            hooks.append(layer.mlp.register_forward_hook(save("mlp_out")))

        is_sliding = cfg.layer_types[li] == "sliding_attention"
        x = layer(
            x,
            attention_mask=slide_mask if is_sliding else full_mask,
            position_embeddings=cos_sin if cfg.layer_rope_theta[li] else None,
            position_ids=pos,
        )
        for h in hooks:
            h.remove()
        out[f"hidden.{li}"] = x[0, sl].float().cpu()
        torch.cuda.synchronize()
        print(f"layer {li:2d} {cfg.layer_types[li][:7]:7s} rope={'y' if cfg.layer_rope_theta[li] else 'n'} "
              f"rms={x[0, -1].float().pow(2).mean().sqrt():.4f} {time.time() - t0:.2f}s")
        del layer, sd
        torch.cuda.empty_cache()

    if n_layers == cfg.num_hidden_layers:
        norm = MuseGlimmerRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps).to(dev)
        norm.weight.copy_(ck.get("model.language_model.norm.weight").to(dev))
        h = norm(x[0, sl])
        out["final_norm"] = h.float().cpu()
        lm = ck.linear("lm_head")
        logits = (h @ lm.T).float()
        out["logits_raw"] = logits.cpu()
        cap = cfg.final_logit_softcapping
        logits = torch.tanh(logits * cfg.output_multiplier / cap) * cap
        out["logits"] = logits.cpu()
        top = logits[-1].topk(10)
        print("top-10 next tokens:")
        for v, i in zip(top.values.tolist(), top.indices.tolist()):
            print(f"  {i:7d} {v:8.3f} {tok.decode([i])!r}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in out.items()}, str(args.out),
              metadata={"prompt": args.prompt, "repeat": str(args.repeat), "act_quant": str(args.act_quant),
                        "save_last": str(keep), "T": str(T)})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
