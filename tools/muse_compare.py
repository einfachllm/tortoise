#!/usr/bin/env python3
"""Compare an engine dump (MUSE_GOLDEN_OUT from `--selftest-prefill`) with a golden dump from muse_golden.py."""

import sys

import torch
from safetensors.torch import load_file


def cos(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return (a @ b / (a.norm() * b.norm() + 1e-30)).item()


def main():
    g = load_file(sys.argv[1])
    e = load_file(sys.argv[2])
    keep = g["logits"].shape[0]
    for l in range(64):
        k = f"hidden.{l}"
        if k not in e or k not in g:
            continue
        a, b = g[k], e[k][-keep:]
        rel = ((a - b).norm() / a.norm()).item()
        if l < 4 or l % 8 == 7 or l >= 48 or rel > 0.05:
            print(f"layer {l:2d}: cos={cos(a, b):.6f} rel_err={rel:.4f} max_abs={((a - b).abs().max()).item():.4f}")
    gl = g["logits"]
    el = e["logits"][-gl.shape[0]:]
    n = min(gl.shape[0], el.shape[0])
    gl, el = gl[-n:], el[-n:]
    print(f"logits: cos={cos(gl, el):.6f} max_abs={(gl - el).abs().max().item():.4f}")
    agree = (gl.argmax(-1) == el.argmax(-1)).float().mean().item()
    print(f"argmax agreement over {n} rows: {agree * 100:.1f}%")
    gp = torch.log_softmax(gl.double(), -1)
    ep = torch.log_softmax(el.double(), -1)
    kl = (gp.exp() * (gp - ep)).sum(-1)
    print(f"KL(golden || engine): mean={kl.mean().item():.5f} max={kl.max().item():.5f}")
    print("golden top5:", gl[-1].topk(5).indices.tolist(), " engine top5:", el[-1].topk(5).indices.tolist())
    for k in ("logits_decode", "logits_verify"):
        if k in e:
            x = e[k]
            ref = gl[-x.shape[0]:]
            kk = (torch.log_softmax(ref.double(), -1).exp() * (torch.log_softmax(ref.double(), -1) - torch.log_softmax(x.double(), -1))).sum(-1)
            print(f"{k}: argmax agree {(x.argmax(-1) == ref.argmax(-1)).float().mean().item() * 100:.0f}%, KL mean {kk.mean().item():.5f} max {kk.max().item():.5f}")


if __name__ == "__main__":
    main()
