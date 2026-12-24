<div align="center">

<img src="https://get.abliter8.ai/doc-assets/github-readme-header.png" alt="abliter8" width="700" />

# Strata FITQ2 for Radeon

**Check the NemoChonk 1.90 bpw kernels and a host RAM refill on Linux before downloading a model.**

<img src="https://img.shields.io/badge/Linux-HIP-FF093A?style=flat-square" alt="Linux HIP" />
<img src="https://img.shields.io/badge/status-hardware%20test-FF093A?style=flat-square" alt="Hardware test" />

</div>

---

<a name="quickstart"></a>
## <img src="https://get.abliter8.ai/doc-assets/quickstart.png" alt="How to start" height="58">

Use Linux with a working AMD compute driver, read and write access to `/dev/kfd` and your AMD render node, Python 3 and the ROCm HIP compiler. Run as your normal user.

**RX 7900 XTX**

```bash
git clone https://github.com/abliter8-ai/strata-fitq2-radeon.git
cd strata-fitq2-radeon
GPU_ARCH=gfx1100 ./check.sh
```

**RX 6800** uses the same checkout. Change the last line to `GPU_ARCH=gfx1030 ./check.sh`.

For a machine with rootless Podman and no local HIP compiler, use `./container.sh` from the checkout. The first run downloads a pinned build image. The test runs offline inside it. On a 7900 XTX plus 780M system, `GPU_ARCH=gfx1100` selects the discrete GPU. The launcher checks its PCI identity again after isolation and stops on a mismatch. For multiple cards of the same type, select one with [ROCR_VISIBLE_DEVICES](https://rocm.docs.amd.com/en/latest/reference/system-optimization/gpu-isolation.html). Check the GPU printed at startup.

For an external GPU, check the selected device, the pinned host copy rate and the PCIe link snapshot in the summary. A link can change speed while idle. The copy test measures one repeated slab and excludes inference.

**Optional idle check** — if a dock has trouble resuming on Linux, run `TEST_IDLE_SECONDS=600 GPU_ARCH=gfx1100 ./check.sh` or use the same prefix with `./container.sh`. The first GPU process exits. After ten minutes the script reads the Linux runtime state, rechecks the PCI address and reruns the test on the same GPU. Include `wake.json` if produced. The test leaves power settings alone. A device that stayed active exercised reopening only.

**What to send back** — the two small files under the printed `results/run.*/` directory, `result.json` and `summary.txt`. If compilation fails, send the first error and your ROCm version. Nothing gets uploaded automatically.

### Stage the real weights

```bash
python3 stage.py --breadchonk
```

[The downloader](stage.py) resumes interrupted transfers and checks every SHA-256 against [pinned revisions](weights.json). It needs Python 3, curl, internet access and about 65 GiB for both full downloads. No login is required. Omit `--breadchonk` to skip the optional adapter. Use `--tier 1.90` or `--tier 3.15` for one pack. Keep each s125 head with its matching pack. [AGENTS.md](AGENTS.md) gives a testing agent the comparison procedure.

**Preview status.** The 1.90 source scored 30/40 on the knowledge section of a separate evaluation with retrieval enabled, below the 32/40 goal. Neither tier has a confirmed desktop Radeon score here. Source fidelity, model behavior and execution speed are separate checks.

### How 38.16 GiB fits on a 24 GB GPU

NemoChonk Nano has about 95 billion parameters and uses about 7 billion per token. In each of 28 mixture-of-experts layers the router picks **10 of 512 experts**. The choice changes with the token. The engine can keep the common computation and frequently selected experts on the GPU, store the remaining experts in system RAM and transfer the ones needed for each step.

| Strata pack | Main file | Routed experts | Other tensors | Optional s125 |
|---|---:|---:|---:|---:|
| [1.90 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-STRATA) | 24.50 GiB | 19.37 GiB | 5.14 GiB | 0.82 GiB |
| [3.15 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-STRATA) | 38.16 GiB | 32.65 GiB | 5.51 GiB | 1.29 GiB |

The main files include a 1.50 GiB embedding table, which stays in host memory, and about 1.19 GiB of vision and projector weights, which this text test leaves unused. The runtime also needs VRAM for context, scratch space and expert scales. At 24 GB, a **16 GiB hot expert region** leaves room for that work. On the recorded workload it covers 78.43% of expert selections at 3.15 and 97.59% at 1.90. A 64 GB host may have enough free memory to pin a complete copy of the expert slabs. Check the reported allocation and actual disk reads.

The 7900 XTX can read local VRAM much faster than the dock can move new data from RAM. An OCuLink cache miss can therefore dominate a decode step. The larger pack gives better source fidelity. The smaller pack puts more of the actively used weights on the card. Test both with the same prompts.

### What BreadChonk changes

[BreadChonk v3](https://huggingface.co/chleba/breadchonk-nano-95b-lora) is a small, optional adjustment to NemoChonk's attention and shared experts. It is worth trying if the base model spends a lot of tokens thinking, runs out of space before finishing, or struggles with coding and tool use. The author reports an average of **975 output tokens instead of 1,446** on a 2,396-task evaluation, with 30 additional solves. Those are the author's results on the merged model. This Radeon comparison tests whether the benefit survives quantization.

The adapter is about 70 MiB and affects 88 projections. It leaves the original files unchanged. Compare time to a correct, complete answer, output length and quality. A shorter answer can finish sooner even at the same decode rate. The runtime adapter and the separately premerged `-loaf` checkpoints can produce different answers because the order of quantization and adaptation differs. Never apply the adapter twice.

<a name="overview"></a>
## <img src="https://get.abliter8.ai/doc-assets/overview-intro.png" alt="Overview" height="58">

[The fixture generator](fixture.py) builds synthetic weights with the shapes and code IDs of three routed experts, one rank-3 adapter and one dense projection. [The test](check.sh) compares GPU output with a CPU reference, then checks that restoring a missing expert from pinned host memory preserves the result. It needs no model files or Hub credentials.

| GPU | Compiler target | Test status |
|---|---|---|
| RX 6800, 16 GB | `gfx1030` | Compiled. Hardware run pending |
| RX 7900 XTX, 24 GB | `gfx1100` | Compiled. Hardware run pending |
| Radeon 8060S, Strix Halo | `gfx1151` | All six numerical checks and the refill passed |
| RX 9060 XT | `gfx1200` | Compiled. Hardware run pending |

> [!IMPORTANT]
> A pass covers these kernels and the copy path. Full model generation, cache hit rate and tokens per second require a separate test. The 8060S uses shared physical memory. A discrete GPU makes the host transfer over PCIe.

<a name="checks"></a>
## <img src="https://get.abliter8.ai/doc-assets/features-whatitdoes.png" alt="What it does" height="58">

- Three expert pairs at 2, 1.75 and 1.5 bits, a rank-3 LoRA residual, FP32 decode and BF16 prefill. The expert and projection checks require cosine of at least 0.9998 and relative L2 below 0.003. The LoRA check requires at least 0.9999 and below 0.0001 respectively.
- One cold expert is cleared on the GPU. The test times 64 copies of its 1,218,560 bytes from pinned memory and reruns the missing work. The maximum absolute difference must be below 0.02. The repeated copy rate is a diagnostic for that link and buffer size.
- [The coverage calculator](profiles/coverage.py) ranks 14,336 expert pairs by recorded selections per byte. It uses 55,050,240 selections from 196,608 public calibration tokens and only the byte lengths of the 1.90 and 3.15 bpw expert slabs. It reports the fraction of these historical selections covered at startup. It does not predict hit rates for a new prompt.

Pass the GiB available for **hot experts alone**, after accounting for the trunk, context, scratch space and other users of VRAM. Compare two example budgets with `python3 profiles/coverage.py 8` and `python3 profiles/coverage.py 16`. These budgets cover 71.42% and 97.59% of the recorded selections. Ranking by smallest slab first covers 19.84% and 64.01% respectively.

For 3.15 bpw, run `python3 profiles/coverage.py 16 --tier 3.15`. A 16 GiB hot region holds 6,471 pairs and covers 78.43% of recorded selections. About 16.65 GiB of expert weights remain outside the hot region. The static replay estimates 138.10 MiB of cold expert traffic per token. Sequential reuse, promotion and eviction can all change that figure.

<a name="credits"></a>
## <img src="https://get.abliter8.ai/doc-assets/acknowledgements.png" alt="Acknowledgements" height="58">

The HIP compatibility headers come from [Strata](https://github.com/abliter8-ai/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2/engine/include/strata/hip_compat). The FITQ2 decoder uses the [FITQ 2.0 format](https://github.com/Morrowmake/fitq).

<a name="licence"></a>
## <img src="https://get.abliter8.ai/doc-assets/licence.png" alt="Licence" height="58">

The Strata headers retain their [MIT notice](STRATA-LICENSE.txt). The portable decoder carries its Apache-2.0 identifier.

---

<sub>abliter8 · Linux Radeon hardware test</sub>
