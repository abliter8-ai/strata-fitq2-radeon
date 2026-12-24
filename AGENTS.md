# Radeon comparison instructions

## Goal

Find the fastest configuration that gives useful, correct answers on this machine. Compare the original 1.90 and 3.15 bpw NemoChonk Nano 95B Strata packs. Use direct model inference. Do not add kittyCart, retrieval, prompt rewriting or external tools. Score the fixed test separately from any retrieval benchmark. Test the optional BreadChonk adapter separately. Keep the user's existing services, driver settings, power policy and model files intact. Keep results local unless the operator asks to share them.

## Identify the hardware first

- Record Linux distribution, kernel, HIP version, selected GPU name and architecture, GPU memory free before launch, CPU, available system RAM, and storage type. Omit serials, addresses, user names, tokens and private paths from shared reports.
- The intended test machine has an RX 7900 XTX 24 GB in an OCuLink dock and an integrated 780M. Select `gfx1100` and confirm the printed name and capacity. For an RX 6800 16 GB select `gfx1030`. Do not assume device 0 or use a graphics-version override. Never substitute the integrated GPU or a CPU run.
- Check the link while transfers are active. Record speed, negotiated width and measured pinned host-to-device GB/s. An idle PCIe reading can be misleading. A physical x16 slot can be wired x4. If the device vanishes or there are GPU resets, stop the workload and report the first relevant error. Use the optional idle test if wake behavior is suspect. Do not change firmware or power settings.
- Verify disk space and read the hashes in `weights.json`. Use `python3 stage.py --breadchonk` if testing the adapter, or `python3 stage.py` for the two base tiers alone. Reuse an existing model directory with `--models`. Do not delete or silently overwrite an unverified file.

## Run the comparison

Use `GPU_ARCH=gfx1100 ./compare.sh --breadchonk` on the XTX or `GPU_ARCH=gfx1030 ./compare.sh --breadchonk` on the 6800. Omit `--breadchonk` for base-only work. The wrapper builds the engine, verifies the weights and runs the test in order. A successful build, model load or numerical check alone is incomplete. Read `results/compare-*/summary.md`, `settings.json`, the answers and each engine log. The 8060S simulation flag is for the test host only.

## Establish a fair baseline

1. Read the README. Run the HIP numerical and pinned refill checks before loading weights.
2. Use the pinned Strata source and this checkout. Record both revisions. Check the build contains the target architecture. Run only one model at a time with the same prompts, token IDs, greedy sampling, output limit and 131,072-token context. Record cold model load separately from prompt processing. Use fresh prompts or disable prefix reuse. Disclose cached tokens.
3. Start with one unmodified run of each tier and no speculative decoding. Verify coherent text, exact arithmetic, valid JSON and complete answers. Record visible answers, generated token count, first-token latency, prefill and decode rates separately. A short exact answer is a quality check. Use the longer generation for speed.
4. For each tier compare plain decoding with the matching s125 head at depths 1 and 2. Check that the engine actually drafted tokens. Report accepted / attempted, end-to-end speed, and first divergence from the plain greedy token IDs. Count lookup and predicted-output hits separately. Never infer speedup just from acceptance. If output differs, investigate before recommending MTP.
5. If BreadChonk is requested, rerun the same two tiers with the pinned rank-32 adapter. Check the engine reports 88/88 targets. Hold the built-in rank-3 residual constant. Do not apply it to a premerged loaf. Compare answers and time to a correct answer against each tier's own baseline. A change to the text is expected. Fewer tokens help only when the answer remains correct.
6. Distinguish the allocated context from the prompt length. Rerun the best candidates at `--context 262144 --prompt-tokens 8192`. On 16 GB compare `--context 65536` as well. Check how many hot experts the change displaced and the effect on transfer and first-token time. Do not claim full-window recall from a short prompt.
7. Confirm the top two configurations with at least three comparable warm runs in alternating order. Report the median and range, with separate measurements for a short request and a longer prompt. If the first two runs disagree, check competing activity, clock changes and cache state before interpreting the difference.

## Diagnose bottlenecks before recommending a configuration

- Read the actual pool log. Check that the public routing counts loaded. This engine copies missed expert weights to VRAM. Check actual disk I/O separately because a file read can hit the OS page cache. Record hot and scratch slots, pinned and unpinned expert counts, observed hit rate, fetched bytes per generated token, disk reads, peak memory and changes in swap. The coverage calculator predicts initial placement only.
- If the system starts paging, reduce the pinned allocation or context and leave room for the OS. Report whether cold experts still fit in RAM. If disk reads occur with ample free memory, check the pinned budget, locked-memory limit and exact pack path. If VRAM runs short, inspect free VRAM and reduce prefill chunk size first. Retain the same context in paired runs.
- Compare cold bytes per token against measured transfer speed. For example, 120 MiB per token at 6 GB/s takes about 21 ms per token before overlap. If the cache hit rate is high and decode is slow, check the selected kernel, clocks and the time in dense projections and routed experts. Avoid blaming OCuLink without measuring traffic.
- Change one variable at a time. Compare 256, 512 and 1,024 prefill chunks when useful. Compare `--heat` against default replacement if the workload evicts common experts. Recheck correctness after each change. Use repeated measurements to choose the best reproducible configuration.

## Report

Lead with the recommended size and settings for this exact host and the reason. Include a table by tier, adapter, draft depth, quality, first-token time, prefill, decode, acceptance, cache hit rate, transferred bytes, disk reads and RAM/VRAM. Mark untested cases and explain failures. Separate measured results from estimates. Include commands, revisions, checksums, result directory and a minimal reproduction for any fault. Do not post raw logs or answers automatically.
