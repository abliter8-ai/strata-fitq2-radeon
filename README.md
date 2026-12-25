<div align="center">

<img src="https://get.abliter8.ai/doc-assets/github-readme-header.png" alt="abliter8" width="700" />

# NemoChonk Nano 95B on Radeon · FITQ2 1.90 and 3.15 bpw

**Compare two real Strata checkpoints on a 24 GB RX 7900 XTX or a 16 GB RX 6800. Test optional BreadChonk and s125 speculative decoding with the same prompts.**

<img src="https://img.shields.io/badge/Linux-HIP-FF093A?style=flat-square" alt="Linux HIP" />
<img src="https://img.shields.io/badge/weights-public%20release-FF093A?style=flat-square" alt="Public release weights" />

</div>

---

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

**Start with 3.15 bpw and 128K context on a 24 GB card.** Compare it with 1.90 bpw to see how much expert traffic the smaller weights save on your machine. On a 16 GB card, start with 1.90. Both use a single GPU with system RAM for the experts that do not fit. On an external GPU, transfer speed and the cache hit rate matter as much as the card's local memory bandwidth.

The 3.15 checkpoint had **0.00406 median KLD** against the original model on a held-out response trace. The 1.90 checkpoint scored **0.02572** on that same trace. Lower means closer to the original token probabilities. Both sizes are public releases. The original preview weights have the same checksums, so existing downloads can be reused. **Strata runs the model directly, without kittyCart or retrieval.** The separate Basalt + kittyCart evaluation tests that combination and does not score this runner.

<a name="quickstart"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

### Run both models on Linux

You need a working ROCm installation with **HIP development tools, hipBLAS and rocBLAS for your GPU**, CMake 3.24 or newer, Ninja, a C++20 compiler, Git, Python 3 and curl. Allow **65 GiB** for the files plus space for the build. No Hub login is needed.

For a **7900 XTX**, including an external card alongside a 780M, run

```bash
git clone https://github.com/abliter8-ai/strata-fitq2-radeon.git
cd strata-fitq2-radeon
GPU_ARCH=gfx1100 ./compare.sh --quality 101
```

For an **RX 6800**, substitute `GPU_ARCH=gfx1030`. The selector checks PCI identity to avoid using the integrated GPU. The 780M can drive the display.

[The runner](compare.sh) checks the selected GPU, [builds a pinned Strata revision](build.sh) with the FITQ2 reader, verifies the downloads, then loads **one model at a time**. The clean baseline skips all 72 built-in rank-3 abliteration projections. Look for `PEFT rank 3 on 0 projections` at startup. No retrieval or external service is involved in generation.

### Compare quality

`--quality 101` gives both sizes the same [36 general questions and 12 applied problems](quality.json). It uses the matched s125 head at **two draft positions**. Run seeds 202 and 303 too before comparing results with the three-seed study below. To isolate one size use `--tier 3.15` or `--tier 1.90`. To test the adapter add `--breadchonk`, which repeats each run with BreadChonk after the base runs. Check `88/88` in the adapter log.

The [Mistral recommendation](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is **temperature 1.0, top-p 1.0, min-p 0.005**. Scored questions use those settings, disabled top-k, neutral penalties and high reasoning effort. Each answer has 2,048 output tokens in total. The first 1,024 can be used for thinking. At the limit the runner closes reasoning and leaves space for the answer. It samples the target model when verifying MTP drafts.

Results stay under `results/compare-*/`. Read `summary.md` and the adjacent JSON and engine logs. The 12 applied questions score the first line. Read the explanations too. A correct number can come with an incorrect justification. The logs show the input settings, thinking counts, final text and drafts accepted and attempted. Nothing is uploaded. An agent should follow [AGENTS.md](AGENTS.md).

### What the comparison showed

We compared **Strata FITQ2 3.15** on a Radeon 8060S with **Hyperflare EXL3 3.16** on two DGX Sparks. Both used the same rendered input token IDs, sampler, output budgets, two draft positions and three seeds. Neither used abliteration, BreadChonk or retrieval. Different engines can draw different samples from the same seed.

| Short answers | Strata 3.15 | Hyperflare 3.16 |
|---|---:|---:|
| Correct answers across 108 attempts | 106 | 105 |
| Questions correct on at least two of three seeds | 35/36 | 35/36 |
| Questions correct on every seed | 35/36 | 34/36 |
| Responses reaching the thinking cap | 3 | 10 |

The answers matched exactly in 104 of 108 pairs. One more differed only in capitalization. Both missed the same book-ordering problem on two seeds. The one-answer lead is too small to rank the two builds. The study compared complete deployments. **The 1.90 pack was outside this head-to-head test.**

We also gave each deployment **12 everyday planning and reasoning problems** at all three seeds. Each answer had to give a conclusion on the first line and a brief explanation. Strata scored 31/36 and Hyperflare scored 32/36 on the first line. **Both finished with 137/144 correct across the two rounds.** The short questions and repeated seeds make this a small comparison, so use it as a starting point for your own workload.

They reached the same conclusion on 30/36 applied attempts. The explanations differed in wording on all 36. For example, both chose 12:28 as the latest time to leave for a ferry. One explained why the next train missed boarding, and the other worked back from the right train. On a room-booking problem Strata sometimes found a valid €734 combination while the minimum was €703.

Both engines exhausted the 1,024-token thinking budget on 11 pairs. All six different conclusions occurred within those 11. Both still returned visible answers. If a complex task fails, check `forced_close` and `thinking` before blaming the weight format. The experiment does not establish that a longer budget would have fixed those errors. Read the explanations as well as the score. The first-line check can miss a contradictory explanation.

### Check the GPU and dock under load

```bash
GPU_ARCH=gfx1100 ./compare.sh
```

With no `--quality` option, [five short questions](prompts.json) use the same sampling settings. A separate 512-token writing prompt uses greedy decoding with thinking closed and up to 128 output tokens to measure performance. The runner compares plain decoding with s125 depths 1 and 2. `--depths 0` runs only the baseline. Compare greedy token IDs **only on the timing prompt**. Keep the score, prefill, decode, first-token latency and expert transfer figures separate.

### Stage the weights first

Use `python3 stage.py --breadchonk` on any machine with Python 3 and curl. [The downloader](stage.py) stages both main packs, both matching s125 heads, the tokenizer and the optional adapter. Rerun after an interruption to resume and verify [SHA-256 checksums](weights.json). Both commands accept `--models /path/to/models` and `--tier 1.90` or `--tier 3.15`. Use `./compare.sh --offline` to require existing weights. The initial build still needs Git access to Strata. Run `./build.sh --fetch-only` ahead of time to cache the source.

### Choose the context

Both cards start at **131,072 tokens**. Eight attention layers store about **10 KiB per token** in this engine. Their main KV cache takes about 1.25 GiB at 128K, 2.50 GiB at 256K and 5 GiB at 512K. Recurrent state, scratch and the optional draft head need extra space. Larger windows reduce the number of experts that fit in VRAM.

```bash
GPU_ARCH=gfx1100 ./compare.sh --context 262144 --prompt-tokens 8192 --depths 0
```

That command allocates a 256K window and actually processes an 8K prompt. Keep those numbers separate when reporting results. Try `--context 65536` on a 16 GB card if expert traffic is high. The engine can request up to 1,048,576 positions. A reservation alone cannot establish long-context accuracy.

### What ran on the test machine

We used a **Radeon 8060S**, a 128K window, a 512-token timing prompt and 128 generated tokens. These are plain greedy runs without drafts or BreadChonk. The 24 GB rows use the updated clean weights. The 16 GB row is from the [earlier tester](https://github.com/abliter8-ai/strata-fitq2-radeon/tree/3ebfaa008914cb58d8a18ac4cac6a3b877b107b2) with the rank-3 residual active. The test capped the GPU allocation at 15 or 23 GiB and used the host file cache. The 8060S shares system memory. These figures do not predict the speed of a discrete Radeon or an OCuLink dock.

| GPU budget | Pack | Expert pool | Decode hits | Fetched per token | Prefill tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|---:|
| 16 GB | 1.90 | 8.85 GiB | 88.61% | 42.76 MiB | 268.9 | 39.2 |
| 24 GB | 1.90 | 16.85 GiB | 98.73% | 4.39 MiB | 297.3 | 42.8 |
| 24 GB | 3.15 | 16.50 GiB | 92.08% | 53.01 MiB | 137.0 | 30.5 |

The earlier tester missed the sum-of-squares question on both packs with thinking closed. With 256 thinking tokens available, both scored 5/5 on the same small diagnostic. Using the quality settings above, the clean 1.90 and 3.15 packs also scored 5/5 both with and without two MTP drafts. Five questions are a quick check. Use the larger set for a quality decision.

In the earlier tester with **8,192 actual prompt tokens** and the same 128K window and 24 GB budget, plain 1.90 reached 272.9 prefill and 40.5 decode tokens/s. Plain 3.15 reached 213.7 and 25.5 tokens/s. The RX 7900 XTX and RX 6800 still need measurements on the physical cards.

### How 38.16 GiB fits on a 24 GB GPU

NemoChonk Nano has about 95 billion parameters and uses about 7 billion per token. In each of 28 mixture-of-experts layers the router picks **10 of 512 experts**. The choice changes with the token. The engine can keep the common computation and frequently selected experts on the GPU, store the remaining experts in system RAM and transfer the ones needed for each step.

| Strata pack | Main file | Routed experts | Other tensors | Optional s125 |
|---|---:|---:|---:|---:|
| [1.90 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-STRATA) | 24.50 GiB | 19.37 GiB | 5.14 GiB | 0.82 GiB |
| [3.15 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-STRATA) | 38.16 GiB | 32.65 GiB | 5.51 GiB | 1.29 GiB |

The main files include a 1.50 GiB embedding table, which stays in host memory, and about 1.19 GiB of vision and projector weights, which this text test leaves unused. The runtime also needs VRAM for context, scratch space and expert scales. At 24 GB, a **16 GiB hot expert region** leaves room for that work. On the recorded workload it covers 78.43% of expert selections at 3.15 and 97.59% at 1.90. On a discrete card the runner reserves 1 GiB of VRAM and uses up to 33 GiB of pinned system RAM for experts, prioritizing those outside VRAM. It reduces this budget to leave 6 GiB of free RAM at allocation. Use `--ram-gib` to set a lower ceiling. Remaining slabs come from the file through the OS cache. File read calls can be served entirely from RAM.

The 7900 XTX can read local VRAM much faster than the dock can move new data from RAM. For each cache miss Strata copies the compressed expert weights to the GPU for computation. It does not compute that expert on the CPU. An OCuLink cache miss can therefore dominate a decode step. The larger pack gives better source fidelity. The smaller pack puts more of the actively used weights on the card. Test both with the same prompts. Use the measured pinned transfer rate in `results/run.*/result.json`. To estimate time spent transferring expert weights before overlap, multiply MiB per token by 1.048576 and divide by GB/s. At 6.5 GB/s, 53.01 MiB costs about 8.6 ms and 4.39 MiB costs about 0.7 ms.

### What BreadChonk changes

[BreadChonk v3](https://huggingface.co/chleba/breadchonk-nano-95b-lora) is a small, optional adjustment to NemoChonk's attention and shared experts. It is worth trying if the base model spends a lot of tokens thinking, runs out of space before finishing, or struggles with coding and tool use. The author reports an average of **975 output tokens instead of 1,446** on a 2,396-task evaluation, with 30 additional solves. Those are the author's results on the merged model. This Radeon comparison tests whether the benefit survives quantization.

The adapter is about 70 MiB and affects 88 projections. It can be enabled independently of the bundled rank-3 weights, which the runner skips. It leaves the original files unchanged. Compare time to a correct, complete answer, output length and quality. A shorter answer can finish sooner even at the same decode rate. The runtime adapter and the separately premerged `-loaf` checkpoints can produce different answers because the order of quantization and adaptation differs. Never apply the adapter twice.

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
