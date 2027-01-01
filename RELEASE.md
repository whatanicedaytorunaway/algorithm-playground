# Release scope

Suggested repository name: **algorithm-playground**

Suggested description: Interactive browser experiments for attention, embeddings, preference learning, distillation, simulated tool calls, reinforcement learning and risk prediction. Synthetic data, inspectable math and local notes.

## Hosting plan

This is a candidate for independent review. No publishing workflow is included. After review and authorization, use a fresh public repository with only the allowlisted files. Use the main branch and choose **Settings → Pages → Deploy from a branch → main → /docs**. Keep the empty .nojekyll marker. See [GitHub's publishing source instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site).

Check the final project path ending in /algorithm-playground/ after deployment. Verify the JavaScript MIME type, worker startup, all eight controls and the absence of application API requests. Files outside docs are still visible in a public repository.

## File and rights review

- docs/index.html and docs/ui.mjs adapt the project's own Chinese interface, inline SVG geometry and CSS. They use system fonts. No bundled imagery, screenshot, recording or external font is required.
- docs/catalog.mjs contains experiment definitions, ranges, explanations and reference identifiers. docs/engine.mjs and docs/worker.mjs implement computation and messaging. The random sampler implements the algorithm directly. No external code package or runtime is vendored.
- tests/reference.py contains the audited standalone mathematical reference and synthetic examples. The remaining tests are development scripts. Node, Python, Playwright and Chromium are separately supplied tools. Their distributions are not part of this release.
- Reading links and titles identify relevant papers. No paper text, diagrams, data files or checkpoints are redistributed. No third-party license file was present in the selected source material. No new license is granted by this package. Public visibility does not grant general reuse rights.
- The versioned storage key prevents accidental collisions with the local application and other project paths. Path scoping is not an access boundary for other scripts on the same origin. Notes are included in manual downloads. Do not commit exports.

ALLOWLIST.txt enumerates the entire candidate, including itself and SHA256SUMS. SHA256SUMS covers every listed file except the checksum file itself. Verify from this directory with `shasum -a 256 -c SHA256SUMS` and check for unlisted files separately before publishing. An independent reviewer should also inspect the source and ownership assumptions.
