# Benchmarking Tortoise

How to measure an engine change so your numbers can be compared with ours. Published Tortoise results use the public [SparkModelBench](https://github.com/Enntity/sparkmodelbench) suite, which runs [RigMark](https://github.com/alexellis/rigmark) and RigMark Quality and adds fidelity and long-context checks.

**The rule:** measure `main` and your change on the **same machine**, with the **same model, flags, benchmark commit and `--trial`**, and report both. Don't compare your result with a number from our README: hardware, clocks and drivers differ.

## 1. Set up the benchmark (once)

You need Python 3.10+, Git and Docker (Docker is used by the `quality` lane).

```bash
git clone --recurse-submodules https://github.com/Enntity/sparkmodelbench
cd sparkmodelbench
git checkout 8efa24774315d969052da9301e3d9f92bbe07553
git submodule update --init --recursive
docker build -t rigmark-quality-runtime:0.4 upstream/rigmark-quality/quality_suite
cp upstream/rigmark/metadata.example.json appliance.json
```

Fill in `appliance.json`: hardware, model and revision, quantization, KV dtype, drafter, context limit, and the exact server flags. Record the GPU clock policy too: `"gpu_clock_capped": false` for stock clocks, or `true` with `"gpu_clock_limit_mhz"`.

Everyone uses the commit above. If we move to a newer one, this page changes and baselines must be measured again.

## 2. Build both versions

Run this from your Tortoise checkout, on your branch, with your changes committed:

```bash
git fetch origin
git worktree add --detach ../tortoise-base "$(git merge-base origin/main HEAD)"
(cd ../tortoise-base && cargo build --release)
cargo build --release
```

## 3. Run the A/B

Keep the machine quiet: no downloads, large copies or other GPU work. Use the same clock and power settings for both runs.

**Start the baseline server** in one terminal, and wait until it is ready:

```bash
../tortoise-base/target/release/tortoise run qwen4 --port 8089 --no-tui
```

**Run the suite** from the `sparkmodelbench` folder in another terminal:

```bash
curl -s http://127.0.0.1:8089/v1/models     # shows the model id to use below
export MODEL=qwen4-35b-a3b-nvfp4
export TRIAL=$(openssl rand -hex 12)        # create once, reuse for both runs

python3 run.py --base-url http://127.0.0.1:8089 --model "$MODEL" \
  --metadata appliance.json --trial "$TRIAL" --out runs/base \
  --lanes decode prefill c4 quality needles fidelity concurrency
```

**Stop the server**, start your build (`./target/release/tortoise`, same flags), and repeat in the same benchmark terminal with `--out runs/change`. Always restart the server between runs, so caches and CUDA graphs don't carry over.

`concurrency` must be named explicitly: the suite skips it by default.

### Which lanes do I need?

| When | Lanes |
| :--- | :--- |
| While iterating on decode | `decode` |
| While iterating on prefill | `prefill` |
| While iterating on batching or scheduling | `concurrency c4` |
| After any change to kernels, precision or KV cache | add `fidelity needles` |
| **Before opening a performance PR** | **all seven, on both builds** |

`fidelity` scores prompt tokens, so it only covers the prefill path. For NemoChonk decode kernels, also run `NEMO_DECODE_NLL=<text file> tortoise serve --model-dir <dir> --selftest-prefill` (8,000+ tokens of text): it compares teacher-forced NLL of the default and the old decode kernels.

## 4. Read the result

Each run writes a full report to `CARD.md` in its output folder. For a decode comparison:

```bash
python3 upstream/rigmark/compare.py runs/base/rigmark.json runs/change/rigmark.json
```

Compare the other lanes from the two `CARD.md` files.

| Lane | What to report | Must hold |
| :--- | :--- | :--- |
| `decode` | Median tok/s for code, prose, structured | All output gates pass |
| `prefill` | Cold and replay tok/s at each depth | Cold runs show `0` cached tokens |
| `concurrency` | Aggregate tok/s at 1, 2, 4, 8 requests | No unexplained regression |
| `c4` | Total time, longest visible gap | All 4 streams complete |
| `fidelity` | Mean NLL, short and 32K | At most `+0.015` nats vs. baseline on each, `0` non-finite |
| `needles` | Passed out of 24 | Not lower than baseline |
| `quality` | Tasks passed out of 12 | Not lower than baseline; rerun if one task flips |

**Is the gain real?** Compare it with the range between repeated samples, not only the medians. If the two ranges overlap, run the A/B again with a new `TRIAL` and the order swapped (change first, then baseline). If the gain doesn't repeat, report it as no measurable change.

## 5. Report it

Paste this into your PR, and add the same numbers to [`benchmarks/PERFORMANCE_LOG.md`](../benchmarks/PERFORMANCE_LOG.md):

```markdown
- Hardware / driver / GPU clocks:
- Model and server flags:
- Tortoise commits: base `<sha>` → change `<sha>`
- SparkModelBench commit and trial:

| Metric | Base | Change | Δ |
| :--- | ---: | ---: | ---: |
| Decode code / prose / structured (tok/s) | | | |
| Prefill cold 8K / 32K / 128K (tok/s) | | | |
| Concurrency 1 / 2 / 4 / 8 (aggregate tok/s) | | | |
| C4 total time / longest gap (s) | | | |
| NLL short / 32K | | | |
| Needles (of 24) / Quality (of 12) | | | |
| Peak GPU memory (GiB) | | | |
```

Attach both `CARD.md` files. Report regressions as well as gains.

Built-in timers and profilers (`NEMO_PROFILE=1`, `nsys`, `ncu`) are for finding bottlenecks. Never quote their timings as results.
