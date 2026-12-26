# Working on Strata for Radeon

Read [the README](./README.md) and [the measured results](./docs/abliter8/repo.json) first. The record applies to revision bccc7c17dac69eb4a902ed5934317d5fba2ef143. The comparison instructions below are the project's own. Follow them for any run on a Radeon.

## Goal

Find the fastest configuration that gives useful, correct answers on this machine. Compare the original 1.90 and 3.15 bpw NemoChonk Nano 95B Strata packs. Use direct model inference. Do not add kittyCart, retrieval, prompt rewriting or external tools. Score the fixed test separately from any retrieval benchmark. Test the optional BreadChonk adapter separately. Keep the user's existing services, driver settings, power policy and model files intact. Keep results local unless the operator asks to share them.

## Identify the hardware first

- Record Linux distribution, kernel, HIP version, selected GPU name and architecture, GPU memory free before launch, CPU, available system RAM, and storage type. Omit serials, addresses, user names, tokens and private paths from shared reports.
- The intended test machine has an RX 7900 XTX 24 GB in an OCuLink dock and an integrated 780M. Select `gfx1100` and confirm the printed name and capacity. For an RX 6800 16 GB select `gfx1030`. Do not assume device 0 or use a graphics-version override. Never substitute the integrated GPU or a CPU run.
- Check the link while transfers are active. Record speed, negotiated width and measured pinned host-to-device GB/s. An idle PCIe reading can be misleading. A physical x16 slot can be wired x4. If the device vanishes or there are GPU resets, stop the workload and report the first relevant error. Use the optional idle test if wake behavior is suspect. Do not change firmware or power settings.
- Verify disk space and read the hashes in `weights.json`. Use `python3 stage.py --breadchonk` if testing the adapter, or `python3 stage.py` for the two base tiers alone. Reuse an existing model directory with `--models`. Do not delete or silently overwrite an unverified file.

## Run the comparison

Use `GPU_ARCH=gfx1100 ./compare.sh --quality 101` on the XTX or `GPU_ARCH=gfx1030 ./compare.sh --quality 101` on the 6800. This verifies the GPU and downloads, builds Strata and runs both tiers. Repeat with seeds 202 and 303. Run the initial pass without BreadChonk. Use `--breadchonk` for the optional paired adapter comparison. Keep the 780M out of the model.

Require zero rank-3 projections on every run. Use the same high-effort prompt IDs, temperature 1, top-p 1, min-p 0.005, disabled top-k, neutral penalties, 1,024 thinking tokens within 2,048 total output tokens and two draft positions. Check actual draft counts. Never treat a matched seed across different runtimes as identical random draws.

Read `results/compare-*/summary.md`, `settings.json`, the answers and each engine log. Report the 36 short questions and 12 applied problems separately. Inspect explanations, especially where the first line disagrees with the text. Count forced closes, empty answers and truncations. Report exact agreement, majority results across seeds, and examples of substantive differences. The published 3.15 versus 3.16 results do not score 1.90. The 8060S simulation flag is for the test host only.

## Measure performance separately

1. Use `GPU_ARCH=gfx1100 ./compare.sh` for the default timing run or select `gfx1030` for the 6800. The five scored prompts have thinking enabled. Only the longer timing prompt uses greedy decoding with thinking closed.
2. Use the pinned Strata source and this checkout. Record both revisions. Check the build contains the target architecture. Run only one model at a time with the same timing prompt IDs, greedy sampling, output limit and 131,072-token context. Record cold model load separately from prompt processing. Use fresh prompts or disable prefix reuse. Disclose cached tokens.
3. Start with one unmodified run of each tier and no speculative decoding. Verify coherent text, exact arithmetic, valid JSON and complete answers. Record visible answers, generated token count, first-token latency, prefill and decode rates separately. A short exact answer is a quality check. Use the longer generation for speed.
4. For each tier compare plain decoding with the matching s125 head at depths 1 and 2. Check that the engine actually drafted tokens. Report accepted / attempted, end-to-end speed, and first divergence from the plain greedy token IDs. Count lookup and predicted-output hits separately. Never infer speedup just from acceptance. If output differs, investigate before recommending MTP.
5. If BreadChonk is requested, rerun the same two tiers with the pinned rank-32 adapter. Check the engine reports 88/88 targets. Confirm zero rank-3 projections on both sides. Do not apply it to a premerged loaf. Compare answers and time to a correct answer against each tier's own baseline. A change to the text is expected. Fewer tokens help only when the answer remains correct.
6. Distinguish the allocated context from the prompt length. Rerun the best candidates at `--context 262144 --prompt-tokens 8192`. On 16 GB compare `--context 65536` as well. Check how many hot experts the change displaced and the effect on transfer and first-token time. Do not claim full-window recall from a short prompt.
7. Confirm the top two configurations with at least three comparable warm runs in alternating order. Report the median and range, with separate measurements for a short request and a longer prompt. If the first two runs disagree, check competing activity, clock changes and cache state before interpreting the difference.

## Diagnose bottlenecks before recommending a configuration

- Read the actual pool log. Check that the public routing counts loaded. This engine copies missed expert weights to VRAM. Check actual disk I/O separately because a file read can hit the OS page cache. Record hot and scratch slots, pinned and unpinned expert counts, observed hit rate, fetched bytes per generated token, disk reads, peak memory and changes in swap. The coverage calculator predicts initial placement only.
- If the system starts paging, reduce the pinned allocation or context and leave room for the OS. Report whether cold experts still fit in RAM. If disk reads occur with ample free memory, check the pinned budget, locked-memory limit and exact pack path. If VRAM runs short, inspect free VRAM and reduce prefill chunk size first. Retain the same context in paired runs.
- Compare cold bytes per token against measured transfer speed. For example, 120 MiB per token at 6 GB/s takes about 21 ms per token before overlap. If the cache hit rate is high and decode is slow, check the selected kernel, clocks and the time in dense projections and routed experts. Avoid blaming OCuLink without measuring traffic.
- Change one variable at a time. Compare 256, 512 and 1,024 prefill chunks when useful. Compare `--heat` against default replacement if the workload evicts common experts. Recheck correctness after each change. Use repeated measurements to choose the best reproducible configuration.

## Report

Lead with the recommended size and settings for this exact host and the reason. Keep the quality comparison separate from throughput. Include a table by tier, adapter, draft depth, quality, first-token time, prefill, decode, acceptance, cache hit rate, transferred bytes, disk reads and RAM/VRAM. Mark untested cases and explain failures. Separate measured results from estimates. Include commands, revisions, checksums, result directory and a minimal reproduction for any fault. Do not post raw logs or answers automatically.

## Model and runtime work

A successful load is the baseline. Match the exact device, workload, required features, input length, reply reserve and concurrency to the engine and weight format. Count shared memory once. Check revisions, hashes, tokenizer, draft heads and licence terms before downloading.

- Reproduce benchmark controls for comparisons. For normal use, verify the release card’s sampling, stopping rules, chat template and actual server behaviour. Keep supported tools, reasoning, audio and vision available. Test each through the intended interface.
- Evaluate credible hardware-specific engines alongside general runtimes. Separate engine gains from changes in quantisation. If a kernel is missing, identify the operation, shape, type, dispatch and build target. Check flags, drivers and upstream patches. When in scope, build or tune it, verify dispatch and compare correctness and speed to a reference.
- Inspect cache and recurrent state layout. Reserve working buffers, other requests and headroom. Test Q8 or FP8 cache against a reference where viable. Separate allocated capacity, actual input and tested recall. A short launch test sets no context ceiling.
- For mixtures of experts, measure routing during prompt processing and generation before fixing placement. Check how many fit, transfers, hit rates, stalls and contention. Consider CPU, GPU and NPU splits including their transfer costs.
- Compare plain decoding with supported multi-token prediction (MTP) and compatible draft heads such as DFlash or DSpark. Inspect the checkpoint, conversion and tokenizer first. Record acceptance, output agreement, memory and end-to-end speed.
- Repeat close results. Retest the best combination with required features together. Report time to first token, prompt and generation rates separately, peak memory, useful context and quality. For concurrent users, include queueing and latency per user alongside aggregate throughput.

## Hand off

**What useful capability or performance did we leave on the table, and what evidence justifies that choice?**

Give the user measured alternatives for speed, concurrency, capability and efficiency. Explain quality costs and let them decide before accepting a loss. Report exact commands, failed checks and the remaining uncertainty.
