# Verification record

Local release candidate, tested on arm64 macOS with Python 3.14.3, Node 26.10.0, Playwright 1.62.1 and Chromium 151.0.7922.34. These results describe the tested cases only. There is no live deployment claim.

## Cross-runtime numerical checks

Run `node tests/parity.mjs` from the repository root. The test executes the independent Python implementation and JavaScript engine in sequence. It checks the full catalog, repeatability, parameter values, frame count, all metrics, every matrix entry, labels and trace text. The test includes defaults, simultaneous lower and upper bounds, intervention cases, and seeds 0, 7, 42 and 999 for randomized modules. Unknown parameters, stepped values off the grid, lower and upper violations, strings, booleans and null parameter values must be rejected.

| Module | Valid | Rejected | Frames | Largest absolute numeric difference |
| --- | ---: | ---: | ---: | ---: |
| Attention | 6 | 25 | 6 | 1.11e-16 |
| Embedding | 6 | 25 | 597 | 6.74248e-4 |
| SFT | 6 | 25 | 350 | 4.44e-16 |
| DPO | 6 | 31 | 407 | 3.55e-15 |
| Distillation | 6 | 31 | 407 | 2.75e-14 |
| Tool calling | 7 | 31 | 21 | 0 |
| Q-learning | 7 | 31 | 518 | 1.11e-16 |
| Risk prediction | 8 | 31 | 649 | 4.44e-16 |
| Total | 52 | 230 | 2955 | 6.74248e-4 |

**One stress case exceeds the usual 1e-10 tolerance.** With embedding learning rate 5, 160 steps, seed 999 and 8 cross-group repetitions, the maximum absolute discrepancy was 0.0006742478402252672. This was discovered during testing. The regression test explicitly allows 0.001 only for this case. The other five embedding cases stayed within 1.63e-14. Small differences in floating-point arithmetic can amplify over repeated updates. Matching random draws does not guarantee identical optimization trajectories. Other platforms and untested parameter combinations may differ further.

The browser sampler implements MT19937 for the supported one-word integer seeds. It forms 53-bit fractions and samples binary actions by rejection to match the reference draw order. This is a teaching sampler. Only the tested trajectories and outputs were compared. Agreement across implementations is not independent scientific validation of the modeling assumptions.

## Browser entry checks

Run `node tests/browser.cjs`. This uses a temporary loopback server that accepts only GET requests for the five runtime assets. It has no computation routes. Both entry points share an origin for the storage separation check. Each row below exercised all eight labs.

| Viewport | Entry | Interactions | Offline rerun after loading |
| --- | --- | --- | --- |
| 1366 × 900 | / | 8 passed | 8 passed |
| 1366 × 900 | /algorithm-playground/ | 8 passed | 8 passed |
| 390 × 844 with touch emulation | / | 8 passed | 8 passed |
| 390 × 844 with touch emulation | /algorithm-playground/ | 8 passed | 8 passed |

The test navigates the visible controls, applies a preset, adjusts a parameter, runs, opens a matrix, plays available timelines, opens an exercise, writes a synthetic note, marks completion, downloads JSON, reloads, resets and reimports. Exported frames were compared with the Node engine within 1e-10 for those browser cases. The Python comparison above is a separate test. Notes containing markup remained text. Fresh path state was empty. A sentinel representing the older application storage key survived. No page errors, unexpected HTTP requests, non-GET requests or page-width overflow were detected in the tested flows.

The checks used isolated test browser contexts. No personal browser profile, screenshots, exports or old run logs are included. No physical phone, Safari, Firefox, fresh offline navigation, production GitHub Pages CDN, custom domain, long-duration storage or exhaustive parameter sweep was tested.
