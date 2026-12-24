<div align="center">

<img src="https://get.abliter8.ai/doc-assets/github-readme-header.png" alt="abliter8" width="700" />

# NemoChonk Nano 95B on Radeon · FITQ2 1.90 and 3.15 bpw

**Compare two real Strata checkpoints on a 24 GB RX 7900 XTX or a 16 GB RX 6800. Test optional BreadChonk and s125 speculative decoding with the same prompts.**

<img src="https://img.shields.io/badge/Linux-HIP-FF093A?style=flat-square" alt="Linux HIP" />
<img src="https://img.shields.io/badge/weights-public%20preview-FF093A?style=flat-square" alt="Public preview weights" />

</div>

---

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

**Start with 3.15 bpw for quality on a 24 GB card.** Compare it against 1.90 bpw to see how much faster a larger expert cache makes your actual workload. On a 16 GB card, start with 1.90. Both use a single GPU with system RAM for the experts that do not fit. On an external GPU, transfer speed and the cache hit rate matter as much as the card's local memory bandwidth.

The 3.15 checkpoint had **0.00406 median KLD** against the original model on a held-out response trace. The 1.90 checkpoint scored **0.02572** on that same trace. Lower means closer to the original token probabilities. Both are preview weights. **Strata runs the model directly, without kittyCart or retrieval.** The separate Basalt + kittyCart evaluation tests that combination and does not score this runner.

<a name="quickstart"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

### Run both models on Linux

You need a working ROCm installation with **HIP development tools, hipBLAS and rocBLAS for your GPU**, CMake 3.24 or newer, Ninja, a C++20 compiler, Git, Python 3 and curl. Allow **65 GiB** for the files plus space for the build. No Hub login is needed.

For a **7900 XTX**, including an external card alongside a 780M, run

```bash
git clone https://github.com/abliter8-ai/strata-fitq2-radeon.git
cd strata-fitq2-radeon
GPU_ARCH=gfx1100 ./compare.sh --breadchonk
```

For an **RX 6800**, use `GPU_ARCH=gfx1030 ./compare.sh --breadchonk` as the last command. The selector checks the GPU's PCI identity before using it. The integrated GPU can keep driving the display.

[The runner](compare.sh) checks the selected GPU, [builds a pinned Strata revision](build.sh) with the FITQ2 reader, verifies the downloads, then loads **one model at a time**. It compares both base models, first alone and then with each matching s125 draft head at depths 1 and 2. `--breadchonk` repeats those runs with the adapter attached. Omit the flag for base models only. For a quicker first comparison use `GPU_ARCH=gfx1100 ./compare.sh --depths 0`.

Each run answers [five short questions and a longer writing prompt](prompts.json) with greedy decoding and thinking closed. The default longer test processes 512 prompt tokens and allows 128 output tokens. Look in `results/compare-*/summary.md` for answer scores, prompt and generation rates in tokens/s, first-token latency, expert traffic and draft acceptance. The adjacent JSON and log files contain the answers, token IDs, model load time, memory placement and first differences from plain decoding. Nothing is uploaded. An agent running these tests should read [AGENTS.md](AGENTS.md).

### Stage the weights first

Use `python3 stage.py --breadchonk` on any machine with Python 3 and curl. [The downloader](stage.py) stages both main packs, both matching s125 heads, the tokenizer and the optional adapter. Rerun after an interruption to resume and verify [SHA-256 checksums](weights.json). Both commands accept `--models /path/to/models` and `--tier 1.90` or `--tier 3.15`. Use `./compare.sh --offline` to require existing weights. The initial build still needs Git access to Strata. Run `./build.sh --fetch-only` ahead of time to cache the source.

### Choose the context

Both cards start at **131,072 tokens**. Eight attention layers store about **10 KiB per token** in this engine. Their main KV cache takes about 1.25 GiB at 128K, 2.50 GiB at 256K and 5 GiB at 512K. Recurrent state, scratch and the optional draft head need extra space. Larger windows reduce the number of experts that fit in VRAM.

```bash
GPU_ARCH=gfx1100 ./compare.sh --context 262144 --prompt-tokens 8192 --depths 0
```

That command allocates a 256K window and actually processes an 8K prompt. Keep those numbers separate when reporting results. Try `--context 65536` on a 16 GB card if expert traffic is high. The engine can request up to 1,048,576 positions. A reservation alone cannot establish long-context accuracy.

### What ran on the test machine

The following are **Radeon 8060S** runs with a 128K window, one 512-token prompt, 128 generated tokens, plain decoding and no adapter. The test capped the GPU allocation at 15 or 23 GiB and used the host file cache. The 8060S shares system memory. These figures do not predict the speed of a discrete Radeon or an OCuLink dock.

| GPU budget | Pack | Expert pool | Decode hits | Fetched per token | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|
| 16 GB | 1.90 | 8.85 GiB | 88.61% | 42.76 MiB | 268.9 | 39.2 |
| 24 GB | 1.90 | 16.85 GiB | 98.65% | 4.74 MiB | 303.4 | 41.6 |
| 24 GB | 3.15 | 16.50 GiB | 90.75% | 61.57 MiB | 151.1 | 27.5 |

All three runs passed four of the five short checks and missed the Python sum-of-squares question. Both packs also generated with BreadChonk attached to all 88 target projections. The 3.15 pack ran at 256K with a 15.24 GiB expert pool. At 128K, the one- and two-token draft runs matched their corresponding plain greedy token IDs on all six prompts, with and without BreadChonk. Some runs proposed no drafts on the long prompt. Check the attempted count before drawing conclusions about MTP.

With **8,192 actual prompt tokens** and the same 128K window and 24 GB budget, plain 1.90 reached 272.9 prefill and 40.5 decode tokens/s. Plain 3.15 reached 213.7 and 25.5 tokens/s. The RX 7900 XTX and RX 6800 still need measurements on the physical cards.

### How 38.16 GiB fits on a 24 GB GPU

NemoChonk Nano has about 95 billion parameters and uses about 7 billion per token. In each of 28 mixture-of-experts layers the router picks **10 of 512 experts**. The choice changes with the token. The engine can keep the common computation and frequently selected experts on the GPU, store the remaining experts in system RAM and transfer the ones needed for each step.

| Strata pack | Main file | Routed experts | Other tensors | Optional s125 |
|---|---:|---:|---:|---:|
| [1.90 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-STRATA) | 24.50 GiB | 19.37 GiB | 5.14 GiB | 0.82 GiB |
| [3.15 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-STRATA) | 38.16 GiB | 32.65 GiB | 5.51 GiB | 1.29 GiB |

The main files include a 1.50 GiB embedding table, which stays in host memory, and about 1.19 GiB of vision and projector weights, which this text test leaves unused. The runtime also needs VRAM for context, scratch space and expert scales. At 24 GB, a **16 GiB hot expert region** leaves room for that work. On the recorded workload it covers 78.43% of expert selections at 3.15 and 97.59% at 1.90. On a discrete card the runner reserves 1 GiB of VRAM and uses up to 33 GiB of pinned system RAM for experts, prioritizing those outside VRAM. It reduces this budget to leave 6 GiB of free RAM at allocation. Use `--ram-gib` to set a lower ceiling. Remaining slabs come from the file through the OS cache. File read calls can be served entirely from RAM.

The 7900 XTX can read local VRAM much faster than the dock can move new data from RAM. For each cache miss Strata copies the compressed expert weights to the GPU for computation. It does not compute that expert on the CPU. An OCuLink cache miss can therefore dominate a decode step. The larger pack gives better source fidelity. The smaller pack puts more of the actively used weights on the card. Test both with the same prompts. Use the measured pinned transfer rate in `results/run.*/result.json`. To estimate time spent transferring expert weights before overlap, multiply MiB per token by 1.048576 and divide by GB/s. At 6.5 GB/s, 61.57 MiB costs about 9.9 ms and 4.74 MiB costs about 0.8 ms.

### What BreadChonk changes

[BreadChonk v3](https://huggingface.co/chleba/breadchonk-nano-95b-lora) is a small, optional adjustment to NemoChonk's attention and shared experts. It is worth trying if the base model spends a lot of tokens thinking, runs out of space before finishing, or struggles with coding and tool use. The author reports an average of **975 output tokens instead of 1,446** on a 2,396-task evaluation, with 30 additional solves. Those are the author's results on the merged model. This Radeon comparison tests whether the benefit survives quantization.

The adapter is about 70 MiB and affects 88 projections. It leaves the original files unchanged. Compare time to a correct, complete answer, output length and quality. A shorter answer can finish sooner even at the same decode rate. The runtime adapter and the separately premerged `-loaf` checkpoints can produce different answers because the order of quantization and adaptation differs. Never apply the adapter twice.

### What s125 MTP changes

The optional draft head proposes likely next tokens. The full model checks them together. Accepted drafts can save work, while rejected drafts and the extra VRAM cost can slow generation. Compare greedy output IDs and time per completed answer with MTP off, then with one and two draft tokens. Use the s125 file from the same directory as the main weights.

<a name="placement"></a>
## <img src="https://get.abliter8.ai/doc-assets/features-whatitdoes.png" alt="What it does" height="58">

[The coverage calculator](profiles/coverage.py) ranks 14,336 expert pairs by recorded selections per byte. It uses 55,050,240 selections from 196,608 public calibration tokens and only the byte lengths of the 1.90 and 3.15 bpw expert slabs. It reports the fraction of these historical selections covered at startup. It does not predict hit rates for a new prompt.

Pass the GiB available for **hot experts alone**, after accounting for the trunk, context, scratch space and other users of VRAM. Compare two example budgets with `python3 profiles/coverage.py 8` and `python3 profiles/coverage.py 16`. These budgets cover 71.42% and 97.59% of the recorded selections. Ranking by smallest slab first covers 19.84% and 64.01% respectively.

For 3.15 bpw, run `python3 profiles/coverage.py 16 --tier 3.15`. A 16 GiB hot region holds 6,471 pairs and covers 78.43% of recorded selections. About 16.65 GiB of expert weights remain outside the hot region. The static replay estimates 138.10 MiB of cold expert traffic per token. Sequential reuse, promotion and eviction can all change that figure.

### Troubleshooting the GPU and dock

Use `GPU_ARCH=gfx1100 ./check.sh` for a 7900 XTX or `GPU_ARCH=gfx1030 ./check.sh` for a 6800. An optional [Podman check](container.sh) provides a pinned compiler environment. Use it to check integer math and pinned memory transfers. The full model comparison needs the native ROCm development libraries.

The selector checks PCI identity to avoid using a 780M by mistake. If more than one device matches, use [ROCR_VISIBLE_DEVICES](https://rocm.docs.amd.com/en/latest/reference/system-optimization/gpu-isolation.html). For a suspected Linux wake issue, `TEST_IDLE_SECONDS=600 GPU_ARCH=gfx1100 ./check.sh` closes the test, waits ten minutes, verifies the same GPU and repeats. It leaves power settings unchanged. The diagnostic writes `result.json`, `summary.txt` and an optional `wake.json` under `results/`. No automatic uploads.

<a name="credits"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

The HIP compatibility headers come from [Strata](https://github.com/abliter8-ai/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/hip_compat). The FITQ2 decoder uses the [FITQ 2.0 format](https://github.com/Morrowmake/fitq).

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

The Strata headers retain their [MIT notice](STRATA-LICENSE.txt). The portable decoder carries its Apache-2.0 identifier.

---

<sub>abliter8 · Linux Radeon hardware test</sub>
