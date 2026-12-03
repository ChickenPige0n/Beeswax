# Inference performance — November 15, 2026

The second optimization round reduces median steady-state pipeline cost by a further **2.3% on CPU** and **12.8% on CUDA** compared with round one. In the latest comparison against the original binary, total reductions are **8.6% CPU** and **24.6% CUDA**. Model precision and the 40 ms block size are preserved.

| Median metric across three runs | Original | Round one | Final | Reduction vs. round one |
|---|---:|---:|---:|---:|
| CPU + int8, median pass cost per block | 15.999 ms | 14.975 ms | 14.629 ms | 2.3% |
| CUDA + fp32, median pass cost per block | 17.503 ms | 15.128 ms | 13.198 ms | 12.8% |
| CPU + int8, best pass cost per block | 15.603 ms | 14.026 ms | 13.847 ms | 1.3% |
| CUDA + fp32, best pass cost per block | 17.367 ms | 14.747 ms | 13.064 ms | 11.4% |
| CPU + int8, processor time per block | 77.083 ms | 69.167 ms | 68.750 ms | 0.6% |
| CUDA + fp32, processor time per block | 16.875 ms | 14.583 ms | 13.125 ms | 10.0% |
| CPU cold startup | 1271.9 ms | 1032.8 ms | 1083.8 ms | 51.0 ms slower |
| CUDA cold startup | 1577.7 ms | 1378.4 ms | 1542.9 ms | 164.5 ms slower |

Processor time sums all process threads and can exceed wall-clock time. These are offline pipeline measurements including capture/output resampling and DSP, without audio-device callbacks or driver latency. They are not individual-block p95/p99 latency measurements. The CPU improvement is modest and timing varied between runs; CUDA showed a larger, consistent gain in this workload. Startup now does additional weight packing.

## Changes

- Batch the pinned VoxLock exports' 32 frequency-band attention paths into 64 band/head pairs. Preserve their shared query/output projections, distinct enrollment keys/values, softmax axis, scaling, and precision.
- Batch the first two mask projections across 32 bands. CPU uses two grouped 1×1 convolutions; CUDA uses two batched matrix multiplications with separate biases and Tanh activations. ORT constant-folds weight concatenations during session creation. Each band keeps its own weights; normalization and the final variable-width mask projection retain their original branches.
- Prefer NHWC kernels in the CUDA provider, combined with the existing heuristic cuDNN algorithm search and TF32 setting. The candidate selected this combination after comparing alternative layouts and search settings on the test GPU.
- Remove obsolete graph branches before ORT optimization. Exact SHA-256 checks restrict attention and mask rewrites to the validated int8 and fp32 exports; custom models keep their original graph.
- Alternate two preallocated recurrent-state output banks. Reuse the previous outputs as the next inputs, keeping CUDA state on-device. This removes the application-level 384 KiB state download and upload per complete CUDA block. Partial tails do not advance state; resets use a persistent zero tensor. The allocator outlives its tensors.
- Treat CUDA provider registration/allocation errors as failures so CPU fallback handles them. Rebuild the mask graph for CPU on fallback, even if CPU selects the same model file.
- Make mixed speech/silence benchmark quality independent of which pass finished fastest. Quality averages all timed passes; performance still reports the best pass.

Model files on disk, the five-frame inference window, silence gate, and thread-count default are unchanged. No application dependencies were added.

## Method and quality

Original: commit `1381523`, preserved as `target/autoresearch/beeswax-bench-baseline.exe`. Round one: attention batching and reusable state buffers, preserved as `target/autoresearch/beeswax-bench-round1.exe`. Final: `target/release/beeswax-bench.exe`. Hardware: Intel i7-12700H, RTX 3050 Laptop 4 GB, Windows, ONNX Runtime 1.30.0. All versions used the installed GPU runtime DLL, the same CPU affinity policy, saved three-second enrollment, and fixed competing-speaker fixture at 0 dB SNR. CPU used five threads; CUDA used two.

Three runs per version per backend were performed serially, rotating the order of the three versions each repetition. Each run warmed up and timed six three-second continuous-speech passes. The table reports the median across the three runs of each metric; median-pass and best-pass values are separate metrics. Raw measurements and the local driver are in `target/autoresearch/round2-comparison.json`, `round2-*.txt`, and `compare_round2.py`.

Absolute timings were higher than in the first-round measurements, so all three binaries were rerun in the latest session. The earlier session measured 11.880 → 10.872 ms on CPU and 13.597 → 11.671 ms on CUDA for original → round one. Those historical measurements remain in `target/autoresearch/comparison.json` and are not combined arithmetically with the latest results. Background applications remained open, and performance on other machines may differ.

| Continuous-speech quality | Original | Round one | Final |
|---|---:|---:|---:|
| CPU SI-SDR improvement | 12.792 dB | 12.792 dB | 12.792 dB |
| CUDA SI-SDR improvement | 12.698 dB | 12.697 dB | 12.698 dB |

Final mixed speech/silence SI-SDR improvement matches round one: 6.345 dB CPU and 6.351 dB CUDA. The original binary selected quality from the fastest timed pass, making its mixed-quality results unsuitable for direct comparison with the corrected average.

The explicit streaming regression compares the original graph with CPU-copied state against the optimized graph/state path across silence, partial tails, recurrent-state reset, and full reset. CPU output matched exactly. CUDA relative RMS error was `0.00050606` (0.0506%), below the 0.2% test tolerance. Both CUDA sessions in this regression use the current provider settings; the speech benchmark above compares the actual old and new binaries, including their different settings. Quality coverage consists of a deterministic synthetic test and one saved speech mixture; it is not a broad multi-speaker evaluation.

## Explored alternatives

CPU thread counts 1/2/3/4/5/6/8, dynamic block scheduling, disabled/shortened spinning, and denormal flushing did not improve the earlier sweep over five threads. CUDA exhaustive convolution search and alternate 1D padding did not consistently beat heuristic search. Batched matrix multiplication was slower on CPU, while grouped convolutions combined with NHWC were slower on CUDA. The selected backend-specific paths avoid those regressions.

Batching the final variable-width mask projections added cost on CPU. Its CUDA prototype also exposed a topological-order mismatch between the pinned exports. That prototype was removed; the final mask layer keeps its original graph. Experimental switches were removed from the application. Python/ONNX prototypes remain under ignored `target/autoresearch`; models specialized with local enrollment stay local.

## Verification and reproduction

Passed formatting, Clippy with warnings denied, default tests, offline/no-default-feature tests, release build, CPU/CUDA smoke tests, and forced CUDA-to-CPU fallback. The graph regression passed on CUDA and on both the GPU runtime's CPU provider and the verified CPU-only runtime. Both CPU regression runs produced exactly matching output.

The integration regression is run in CI after vendoring the CPU runtime/models. It is explicitly ignored by ordinary unit tests so development without model assets remains supported.

```powershell
cargo fmt --all -- --check
cargo clippy --all-targets --locked -- -D warnings
cargo test --locked
cargo test --no-default-features --offline
cargo build --release --locked
cargo test --release --locked --lib batched_graph_preserves_streaming_inference -- --ignored --nocapture
.\target\release\beeswax-bench.exe

# CUDA regression and benchmark, when installed:
$env:BENCH_BACKEND = 'cuda'
cargo test --release --locked --lib batched_graph_preserves_streaming_inference -- --ignored --nocapture
.\target\release\beeswax-bench.exe
Remove-Item Env:BENCH_BACKEND

# Reproduce the round-one graph/provider choices with state-buffer reuse:
$env:BEESWAX_BATCH_MASKS = '0'
$env:BEESWAX_CUDA_NHWC = '0'
.\target\release\beeswax-bench.exe
Remove-Item Env:BEESWAX_BATCH_MASKS
Remove-Item Env:BEESWAX_CUDA_NHWC

# Disable attention independently for diagnostics:
$env:BEESWAX_BATCH_ATTENTION = '0'
.\target\release\beeswax-bench.exe
Remove-Item Env:BEESWAX_BATCH_ATTENTION
```

The normal vendor checksum command rejects the locally installed GPU runtime because it expects the release package's CPU DLL. The separately downloaded `target/perf-runtime/onnxruntime.dll` and existing model files passed the vendor checksum checks without replacing the GPU installation.

The rebuilt application is `target/release/beeswax.exe`. Running executables were preserved as `beeswax-before-inference.exe` and `beeswax-before-mask-batching.exe` in that directory so builds could proceed without terminating the app. Restart the app to use the latest binary.
