# Algorithm Playground

A browser lab for inspecting eight small machine learning experiments. Change a parameter, run the computation, and inspect the numbers behind the plot. The interface and exercises are in Simplified Chinese. This guide covers the controls in English and Chinese.

The browser executes the math in a JavaScript module worker. The experiments use hand-designed inputs or synthetic data. They do not train a large language model. No inference service, API key, account, package installation, or model download is required to use the site.

## Preview

From the repository root, use any static host that serves JavaScript modules with a JavaScript MIME type. For example, with Python 3 available:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [the preview](http://127.0.0.1:8000/) in a modern browser. Stop the preview with Ctrl+C. Python only serves files here. Opening the HTML as a file can prevent modules and workers from loading. Once the page and worker are loaded, you can rerun experiments without connectivity. A fresh page load still needs the static host.

## Try it in two minutes

1. Select 自注意力 (attention). Click 看. With the defaults, its attention weight on 飞鸟 is about 0.6151. Use the matrix menu to inspect Q, K, V and the output. Click a cell for more precision.
2. Choose 固定当前结果作对照 (pin baseline), enable 因果掩码 (causal mask), then click 运行实验 (run). The same cell drops to zero. The preset 对照实验 also sets projection strength to zero, so use the manual controls to isolate masking.
3. Switch to 词向量 (embedding). Scrub the timeline, press 播放 (play), and inspect the gradients. The first metric drives the chart. The orange line represents the pinned run. Differences use the matching step or the last available baseline step. Matrix colors scale independently.
4. Expand 查看参考答案 to check an exercise. 复位 restores defaults and reruns. It keeps notes, progress and the pinned baseline. Switching labs or refreshing clears the temporary comparison.
5. Use 导出实验 for a local JSON file. It includes the last executed parameters, frames, selected step, baseline parameters if present, completion flag and **notes**. 导入配置 reruns the main configuration, ignoring stored results. Imported notes are displayed separately. Import does not restore the baseline, playback position or completion state.

## 中文速用

用上面的命令启动静态预览，在浏览器打开页面。桌面用左侧目录，窄屏用顶部菜单。先运行默认设置，再固定结果，改变一个参数并点击「运行实验」。点击矩阵格子查看数值，切换菜单检查张量或梯度。曲线可以回放。「对照实验」会固定当前结果并应用预设，可能同时改变多项参数。

每个模块有数据说明、练习和参考答案。「复位」不会清空笔记与进度。刷新后按上次运行的参数重算。导出含笔记，分享前请检查。导入只重跑主配置，原笔记不被覆盖。浏览器存储按站点来源和项目路径区分，同一来源的其他页面仍可能读取这些记录。请勿填写敏感内容。工具调用只模拟查库存与报价，不接入真实模型或外部工具。

## What runs

| Experiment | Computation | Suggested observation |
| --- | --- | --- |
| [Attention](https://arxiv.org/abs/1706.03762) | One scaled dot-product head on fixed four-dimensional vectors | Which entries vanish under a causal mask? |
| [Embedding](https://arxiv.org/abs/1301.3781) | Full-softmax Skip-gram with two trainable tables | Compare cosine similarity after adding cross-group contexts. |
| [SFT](https://arxiv.org/abs/2203.02155) | One shared binary logit for conflicting prompt and response targets | Try a prompt weight of one. |
| [DPO](https://arxiv.org/abs/2305.18290) | Binary policy and fixed reference over two answers | Balance the two preference directions. |
| [Distillation](https://arxiv.org/abs/1503.02531) | Three student logits, hard target and temperature-scaled KL | Can the loss fall while the student copies a mistake? |
| [Tool calling](https://arxiv.org/abs/2210.03629) | Rule-based simulation of two in-memory functions | Reduce the retry budget. No order is placed. |
| [RL](https://arxiv.org/abs/1312.5602) | Tabular Q-learning in a six-state corridor | Turn off exploration. The linked paper extends Q-learning to deep networks. |
| [Risk prediction](https://arxiv.org/abs/1706.04599) | Logistic regression on 120 generated training and 60 holdout rows | Reverse a feature relationship during evaluation. The link offers further reading on calibration. |

The papers are background reading. These demonstrations do not reproduce published benchmarks. The small models, seeds and test-set controls support learning, not performance claims.

## Data handling

No analytics, external assets, cloud sync or application network API. The host receives ordinary static file requests. Paper links leave the site only when opened. The UI stores notes, completion and the last executed configuration in localStorage under a versioned key scoped to the project directory. Other pages on the same origin can access localStorage. Avoid sensitive information. Clearing site data or switching origins may remove access to records. Keep exported files private if they contain notes.

## Development

Only `docs/` is served. It includes the HTML, UI, static parameter catalog, worker and engine. All asset references are relative. The optional Python reference and tests live outside the site.

```sh
node tests/parity.mjs
node tests/browser.cjs
```

Use Node 20+ and Python 3.12+ for parity. The browser test also needs a developer-provided Playwright installation and matching Chromium. See [verification](VERIFICATION.md) for measured errors and limits, and [release notes](RELEASE.md) for scope and hosting.
