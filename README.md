# Weightbench

A local CPU workbench for a small handwritten digit classifier. Train a network, compress its
weights, inspect where predictions change and export the measured models. The browser and CLI
use the same JavaScript inference kernels. No npm packages, accounts, API calls or runtime
dataset downloads are needed.

## Start

Use Node 24 from the extracted project root. Run `node server.mjs` and open
<http://127.0.0.1:4173>. Stop with Ctrl+C. The server binds only to loopback.
Set PORT to use another port. A modern browser with ES modules, Web Workers and
Web Crypto is required. Opening index.html directly won't start the worker.

1. The first run evaluates the published test split. For experiments, switch to
   **Validation** and adjust the pruning percentage. Only the sparse model changes.
   Keep the tab in the foreground and rerun to check timing variability.
2. Select a model row. Review its weight and logit errors, then step through **New errors**,
   **Fixed**, **Changed** or all incorrect examples. Row numbers start at 1 in the original files.
   Below, inspect confidence bins and the true-by-predicted confusion matrix.
3. **Save .wbt** downloads the selected binary. **Export run** saves a JSON report with
   all four binaries, hashes, data attribution, training record, metrics, user agent,
   timestamp and raw block timings. Exports always reflect the last completed run.
   Only settings persist in browser storage. Reloading remeasures timing.

## CLI and verification

Run these commands from the root. Use fresh output directories. The CLI refuses to overwrite files.

```sh
node src/cli.mjs --split validation --prune 45 --rounds 32 --out runs/trial
node src/cli.mjs --replay evidence/test.json --out runs/replay
node src/cli.mjs --replay /path/to/report.json --out runs/browser
node src/train.mjs runs/retrained
```

Options are test or validation, integer 0–100 pruning and 12, 32 or 80 rounds.
Default settings are test, 60 and 32. Without an output path the CLI creates runs/<timestamp>.
It writes four binary files plus report.json and verifies each file's actual length and bytes.
Replay checks the embedded files against fresh compression, decodes them, checks the provenance
and metrics (absolute tolerance 1e-11 across engines), then measures again. Runtime, timestamp
and timing samples are deliberately replaced. The report is unsigned. Compare a trusted
digest if authenticity matters. Training with no path replaces the bundled checkpoint.

```sh
sh tests/verify.sh
sh tests/verify.sh --browser
```

The first command requires a POSIX shell, Node and Python 3.12+ with its standard library.
It retrains into a temporary directory, compares checkpoint bytes, tests all codecs,
checks split membership and failure examples, rejects altered reports, replays the reference
run and runs a second implementation against the saved and freshly written files.
The Python implementation reconstructs dense matrices independently, checks every code,
scale and pruning decision, and recomputes inference, metrics and timing quantiles.

The second command adds Python Playwright and a locally available Chromium executable.
Set CHROMIUM to its path if needed. It tests downloads and CLI replay across runtimes,
filters, sample navigation, the validation split, 100% pruning, persistence, narrow screens
and absence of off-origin requests. Tested with Node 24.22.3, Python 3.12.14,
Playwright 1.62.0 and Chromium 156 on Linux x64. Byte-identical retraining is tested
in this environment. Other math libraries may round differently.

## Held-out results

[Reference run](evidence/test.json) on an AMD EPYC 9V74 cloud CPU, Node 24.22.3, 80 timed
blocks per format, 1,797 test images. Each file includes biases, header and format metadata.
These are uncompressed serialized byte counts, separate from runtime heap use.

| Format | Bytes | Correct | Accuracy | ECE | Log loss | Logit RMSE | p50 µs | p95 µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense FP32 | 14,448 | 1,723 | 95.88% | 1.87% | 0.1477 | 0 | 4.607 | 6.195 |
| Sparse FP32, 60% pruned | 7,465 | 1,596 | 88.81% | 3.15% | 0.3949 | 3.3017 | 3.150 | 4.346 |
| INT8 | 4,024 | 1,723 | 95.88% | 1.88% | 0.1473 | 0.0552 | 5.124 | 8.746 |
| Packed INT4 | 2,248 | 1,721 | 95.77% | 1.92% | 0.1595 | 0.8724 | 4.627 | 6.341 |

**For storage with stable decisions, start with INT8.** It saved 72.15% and preserved all test
labels predicted by dense, though scores changed. It also took longer at the median here.
INT4 saved 84.44% with a two-example net loss. The median difference from dense is small
enough that repeated timings matter. Sparse ran fastest in this sample at a substantial
accuracy cost. At zero pruning, CSR actually uses more space than dense.

### Where it fails

- The dense baseline mistook 12 sevens for nines. Test row 78 is a two classified
  as one with 99.98% confidence. Both quantized models keep this error. For the
  1,679 dense predictions at or above 90% confidence the mean confidence was 99.55%
  and accuracy was 98.51%. A small overall calibration error can hide confident failures.
- INT4 changed 22 labels. Ten were newly wrong, eight newly right and four changed
  between wrong classes. On row 564 the correct dense prediction of one at 53.51%
  became six at 86.98%. On row 923 an eight prediction became the correct seven.
  A small net accuracy difference understates the number of changed decisions.
- With 60% pruning, 142 answers were lost and 15 recovered. The eight-to-nine
  confusion rose from five to 27. Row 431 went from a correct seven at 76.85%
  to five at 99.17%. This is one-shot pruning with no retraining or recalibration.
  These results describe one checkpoint and writer split. Treat small score gaps
  cautiously and avoid tuning on the test view.

## Reproduction details

[Data and attribution](data/README.md) cover the two unchanged UCI files, checksums and
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) terms. E. Alpaydin & C. Kaynak,
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, 1998.
Retain attribution with redistributed data or exports.

- **Training.** Inputs are block counts divided by 16. The original test set uses disjoint
  writers. A seeded shuffle within each training class reserves the rounded one-sixth
  for validation (639 rows). The other 3,184 train a fully connected 64 → 48 ReLU → 10
  softmax classifier. See src/train.mjs for xorshift initialization, mini-batch Adam,
  step sizes and cross-entropy gradients. We selected epoch 49 of 50 by validation
  log loss, then cast the weights and biases to FP32. The test file is never read by
  training. model/training.json holds the curve and seeds. Validation performance
  benefits from checkpoint selection and may share training writers.
- **Timing.** After evaluation, each model warms up for four blocks. Measurement
  rotates the first model to reduce order effects. Every block makes 512 sequential
  batch-one calls on a shared cyclic row order. It includes input lookup, both affine
  layers, ReLU and a logit checksum. Conversion, file I/O, softmax, metric computation
  and rendering are excluded. We report nearest-rank p50 and p95 of block means
  in microseconds per input. These percentiles describe throughput variability.
  Single-request tail latency is outside this measurement. JIT, load, timer precision and CPU frequency matter.
  The benchmarks use JS numbers, with no native integer dot product or speed guarantee.
- **Scores.** Softmax uses max subtraction. Log loss uses natural logarithms.
  Multiclass Brier sums squared probability errors over classes before averaging by
  sample. Top-label ECE averages absolute accuracy–confidence gaps weighted by bin
  population. Ten equal-width bins include the lower endpoint and the last includes 1.
  Weight errors cover 3,552 matrix elements, including dropped zeros. Logit errors cover
  ten raw scores per row. All errors use the dense model as reference. Each reload
  is separately compared with the same format before serialization using Object.is
  for every logit. No tolerance is applied to that check.

### WBT1 file layout

Little-endian, no padding. Eight bytes start each file with ASCII WBT1, one kind byte
(0 dense, 1 sparse, 2 INT8, 3 INT4), then dimensions 64, 48, 10 as unsigned bytes.
The hidden and output layers follow in order. Each starts with one FP32 bias per output
row. Matrices have output rows and input columns. For the two layers respectively there
are 48 × 64 and 10 × 48 weights.

| Format | Layer payload after biases |
|---|---|
| Dense | Row-major FP32 weights |
| Sparse | Unsigned 16-bit row offsets including terminal nnz, then nnz unsigned byte column indices, then nnz FP32 weights |
| INT8 | FP32 scales by row, then row-major signed bytes |
| INT4 | FP32 scales by row, then consecutive two's-complement nibbles, earlier code in the low half |

Sparse drops round(layer size × pruning fraction) smallest absolute values per matrix.
Ties follow row-major order. Quantization uses a symmetric peak/127 or peak/7 scale
rounded to FP32 (1 for a zero row). Divide by the stored scale, round to nearest
with ties toward positive infinity, clamp to ±127 or ±7. Inference accumulates
code × floating input, applies the row scale once and adds bias. Sparse inference
walks stored columns. No dense expansion occurs in the measured paths.
The internal training file weights.f32 instead contains the two dense matrices
followed by the two bias vectors, all little-endian FP32.
