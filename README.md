**Agents** · Read [AGENTS.md](./AGENTS.md) before setup. [Project data](./docs/abliter8/repo.json)

![Strata on AMD Radeon. Ten of 512 experts are selected for each token in one specialist layer. The positions are illustrative.](./docs/abliter8/hero.png)

# Strata for Radeon

Which version should you put on a 24 GB Radeon? Start with **1.90 bpw** for faster replies. Try **3.15 bpw** if you want output closer to the original model. This Linux runner builds Strata and compares both files on the same questions.

[Source](https://github.com/abliter8-ai/strata-fitq2-radeon/tree/bccc7c17dac69eb4a902ed5934317d5fba2ef143) · [1.90 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-STRATA/tree/9d4fdd2858a14f1b79279082b125f49a1aa98dee) · [3.15 bpw](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-3.15bpw-STRATA/tree/89bfbb2c6cba219627651a0bd370f9272bc2b0d9)

## How it fits

A 95 billion parameter model sounds like a poor fit for a 24 GB graphics card. But it only uses about 7 billion parameters for each token. Strata keeps the parts it uses most often on the GPU and fetches the rest from system RAM as needed. In each specialist layer, the model chooses ten groups of weights, or *experts*, out of 512. The dots above illustrate one possible choice.

## How well did it answer?

The 1.90 bpw pack answered 40 questions on a Radeon 8060S with 128 GB of shared memory. The test gave no worked examples and used temperature zero.

![34 of 40 correct on this set. Coding had the most misses.](./docs/abliter8/tasks.png)

| Task | Passed |
| --- | --- |
| Following instructions and using tools (IFEval + Tool) | 10 / 10 |
| Science and technical knowledge (MMLU-Pro STEM) | 10 / 10 |
| Maths (MATH-500) | 9 / 10 |
| Coding (LiveCodeBench v6) | 5 / 10 |
| **Total** | **34 / 40** |

Five of the six misses were on coding questions. Try your own code before choosing this version for an agent. Ten questions per category make this a small sample. [Question sets and results](https://huggingface.co/abliter8-ai/Mistral5-Nemochonk-Nano-FITQ2-1.9bpw-STRATA/blob/3197dfc3ba4654049cf42ebc278b63be8a3051e0/README.md#L122-L143)

## What do the extra gigabytes buy?

Main file sizes from the Strata Radeon repository paired with its published median divergence on the same response trace. KLD measures how far token probabilities moved from the reference. It cannot tell you how many questions the model answered correctly.

![The smaller 24.50 GiB file diverged more from the original model. The 38.16 GiB file preserved token probabilities more closely.](./docs/abliter8/scatter.png)

| Pack | Main file (GiB) | Median KLD |
| --- | --- | --- |
| 1.90 bpw | 24.50 | 0.02572 |
| 3.15 bpw | 38.16 | 0.00406 |

The 1.90 bpw file saves 13.66 GiB. The larger 3.15 bpw file stays closer to the original token probabilities on this trace. Test both on tasks that matter to you. [Source](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/README.md#L21) [File sizes](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/README.md#L134-L143)

## Try a small test without the weights

With Git and Python 3, you can replay recorded expert selections without a GPU. An expert is a part of the model that handles some tokens. These commands ask how many past selections a 16 GiB cache could cover.

```sh
git clone https://github.com/abliter8-ai/strata-fitq2-radeon.git
cd strata-fitq2-radeon
git checkout --detach bccc7c17dac69eb4a902ed5934317d5fba2ef143
python3 profiles/coverage.py 16 --tier 1.90
python3 profiles/coverage.py 16 --tier 3.15
```

Look for `frequency_per_byte.selection_pct`. With 16 GiB set aside **just for experts**, the estimates are 97.59% and 78.43%, respectively. Actual hit rates depend on your prompts. Leave additional space for context, buffers and other weights. [Check the source](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/README.md#L160-L164)

## Compare both packs on an RX 7900 XTX

From the checkout above, use Linux with working ROCm, HIP development tools, hipBLAS, rocBLAS, CMake 3.24+, Ninja, C++20, Git, Python 3 and curl. Allow **65 GiB of disk plus build space**. This command builds the patched engine, downloads and verifies both packs, then runs the 48 questions in sequence.

```sh
GPU_ARCH=gfx1100 ./compare.sh --quality 101
```

Confirm `gfx1100` and `PEFT rank 3 on 0 projections` in the logs. Open `results/compare-*/summary.md` and the adjacent JSON. The suggested seed is 101. The community report does not specify its seed. A successful launch alone tells you little about answer quality. [Check the source](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/README.md#L26-L48)

In a [separate community test](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/README.md#L105-L132), A 5G Tower reported **46 correct answers out of 48** with each pack. The smaller file generated 73 tokens per second and the larger file generated 49. The hardware and questions differ from the 40-question test above.

These tests cover text. The main files include vision weights, but this run did not test images. Measure long prompts separately. A configured window tells you how much space was reserved. It cannot establish how well the model recalls a fact at the end of a book.

## Code and licences

[Build script](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/build.sh) · [Upstream Strata](https://github.com/abliter8-ai/Strata/tree/1503ce9f3b2b175c7b1feb74c1f2dd5cf58656e2) · [FITQ2 reader patch](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/engine/fitq2.patch) · [Radeon HIP kernels](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/src/strata_fitq2_kernels.cuh)

The [Strata headers](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/STRATA-LICENSE.txt) retain their MIT notice. The [portable decoder](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/src/fitq2_swar.h#L1) identifies Apache-2.0. These notices cover their respective components. Check [the source notices](https://github.com/abliter8-ai/strata-fitq2-radeon/blob/bccc7c17dac69eb4a902ed5934317d5fba2ef143/README.md#L175-L180) and the [Mistral model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) before redistribution.
