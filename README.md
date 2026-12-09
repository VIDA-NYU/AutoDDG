# 🏷️ AutoDDG: Automated Dataset Description Generation using Large Language Models

<div align="center">
  <p>
    <a href="https://arxiv.org/abs/2502.01050"><img src="https://img.shields.io/badge/arXiv-2502.01050-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv"></a>
    <img src="https://img.shields.io/static/v1?label=UV&message=compliant&color=2196F3&style=flat-square" alt="UV">
    <img src="https://img.shields.io/static/v1?label=RUFF&message=lint%2Fformat&color=9C27B0&style=flat-square&logo=ruff&logoColor=white" alt="Ruff">
    <img src="https://img.shields.io/badge/Black-formatted-000000?style=flat-square&logo=python&logoColor=white" alt="Black formatted">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python >= 3.10">
    <img src="https://img.shields.io/badge/OpenAI-Model-blue?style=flat-square&logo=openai" alt="OpenAI">
    <img src="https://img.shields.io/badge/Local-LLM-green?style=flat-square&logo=huggingface" alt="Local LLM">
  </p>
</div>

## Overview

This repository contains the official implementation for the **SIGMOD 2026** paper:

> **AutoDDG: Automated Dataset Description Generation using Large Language Models**

AutoDDG is an automated system for generating comprehensive, accurate, readable, and concise dataset descriptions. The framework combines a data-driven approach to summarize dataset contents with large language models (LLMs) to enrich summaries with semantic information and produce human-readable descriptions. AutoDDG supports both API-based (OpenAI) and local LLM (transformers) modes, providing flexibility for different deployment scenarios.

## Installation

### Install from PyPI (Recommended)

Install the latest stable release from PyPI:

```bash
pip install autoddg
```

### Development Installation

Clone the repository and install dependencies via [uv (recommended)](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/VIDA-NYU/AutoDDG.git
cd AutoDDG
uv sync
# If you do not have uv installed:
# * `curl -LsSf https://astral.sh/uv/install.sh | sh`
# * or look at https://docs.astral.sh/uv/getting-started/installation/
```

Then launch Jupyter Lab to explore:

```bash
uv run --with jupyter jupyter lab
```

Alternatively, install directly via pip:

```bash
pip install git+https://github.com/VIDA-NYU/AutoDDG@main
```

**Data profiling** uses [atlas-profiler](https://github.com/VIDA-NYU/atlas-profiler) 0.1.0 or
later. Until that version is on PyPI, `uv sync` installs it from GitHub (see `[tool.uv.sources]` in
`pyproject.toml`); with pip, install it first, at the commit pinned in `uv.lock`:

```bash
pip install git+https://github.com/VIDA-NYU/atlas-profiler@9cc1b2809d5088efac956125b86e720dc084dd01
```

atlas-profiler depends on PyTorch for its optional spatial column classifier, so installs include
`torch`. AutoDDG does not run the classifier unless you ask for it with
`profile_dataframe(df, geo_classifier=True)`.

**For local LLM support** (Qwen, Llama, etc.), install with optional dependencies:

Using uv (recommended):
```bash
uv sync --extra local-llm
```

---

## Getting Started

AutoDDG supports both **API-based** (OpenAI) and **local LLM** (transformers) modes.

### Using OpenAI API

The simplest way to use AutoDDG is with an OpenAI API client:

```python
from openai import OpenAI
from autoddg import AutoDDG

# Setup OpenAI client
client = OpenAI(api_key="sk-...")

# Initialize AutoDDG
autoddg = AutoDDG(client=client, model_name="gpt-4o-mini")

# Generate description from a small CSV sample
sample_csv = """Case_ID,Age,BMI
C3L-00004,72,22.8
C3L-00010,30,34.15
"""

prompt, description = autoddg.describe_dataset(dataset_sample=sample_csv)

print(description)
# >>> This dataset contains medical information about patients, including their unique Case_ID, Age, and Body Mass Index (BMI). etc.
```

### Using Local LLM

AutoDDG also supports local LLMs via transformers (Qwen, Llama, etc.):

```python
from autoddg import AutoDDG

# Initialize AutoDDG with local LLM
autoddg = AutoDDG(
    client=None,
    model_name="Qwen/Qwen2.5-7B-Instruct",  # or any HuggingFace model
    use_local_llm=True,
    local_llm_device="cuda",  # or "cpu" if no GPU
    local_llm_dtype="bfloat16",  # or "float16", "float32"
)

# Generate description
sample_csv = """Case_ID,Age,BMI
C3L-00004,72,22.8
C3L-00010,30,34.15
"""

prompt, description = autoddg.describe_dataset(dataset_sample=sample_csv)
print(description)
```

**Note:** For local LLM support, ensure you have installed the optional dependencies:
```bash
pip install transformers torch
```

### Using Claude Code or Codex

AutoDDG can use a coding-agent CLI as its LLM, with that CLI's own login (for example a Claude or
ChatGPT subscription) instead of an API key:

```python
from autoddg import AutoDDG, ClaudeCodeClient, CodexClient

# Claude Code (`claude` installed and logged in)
autoddg = AutoDDG(client=ClaudeCodeClient(), model_name="claude-sonnet-5-5")

# Codex (`codex` installed and logged in)
autoddg = AutoDDG(client=CodexClient(), model_name="gpt-6.1-sol")
```

Each completion is one headless CLI call, run in an empty temporary directory:

- `ClaudeCodeClient` runs `claude -p` with no tools, no saved session and `--safe-mode`, so your
  CLAUDE.md, hooks, plugins, skills and MCP servers stay out of the prompt. AutoDDG's system
  message replaces Claude Code's system prompt.
- `CodexClient` runs `codex exec` as an ephemeral run in a read-only sandbox, without your
  `config.toml`. Codex has no system-prompt option, so the system message is placed before the
  prompt. Codex still reads `AGENTS.md` from its home directory; pass `codex_home="..."` to use a
  separate home, logged in once with `CODEX_HOME=... codex login`.

Notes:

- Neither CLI has a temperature setting; it is ignored, with a warning if it is not 0.
- Each call starts a CLI process and carries the agent's own instructions (about 1,000 input
  tokens for Claude Code and 17,000 for Codex in our tests), so calls are slower than an API.
  Group prompting and multi-threading in the semantic profiler work with both clients.
- Both clients take `effort=`, `timeout=`, `extra_args=` and `env=`. Pass a path as the first
  argument to use a specific CLI build, e.g. `CodexClient("/opt/codex/bin/codex")`.
- The evaluators (`GPTEvaluator` and the pairwise evaluators) still need an OpenAI-compatible
  client.

### Semantic Profiler Processing Modes

AutoDDG provides multiple processing modes for semantic profiling to optimize performance based on your use case:

| Mode | OpenAI API | Local LLM | Description |
|------|------------|-----------|-------------|
| **Sequential** | ✅ | ✅ | Default mode, processes columns one by one |
| **Multi-threading** | ✅ | ❌ | Concurrent processing for faster execution |
| **Group-prompting** | ✅ | ✅ | Processes multiple columns in one prompt |
| **Batch processing** | ❌ | ✅ | Efficient GPU utilization for local models |

#### Sequential Mode (Default)

The default mode processes columns sequentially. Works with both API and local LLMs:

```python
# Sequential mode (default)
semantic_profile = autoddg.analyze_semantics(dataframe)
```

#### Multi-threading Mode (OpenAI API Only)

Use multi-threading to process columns concurrently for faster execution. **Only available for OpenAI API clients:**

```python
# Multi-threading mode (OpenAI API only)
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_multi_threading=True,
    max_workers=32,  # Optional: number of concurrent workers
)
```

#### Group-prompting Mode (Both API and Local LLM)

Process multiple columns in a single prompt to reduce API calls. Efficient for both API and local LLMs:

```python
# Group-prompting: process all columns at once
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_group_prompting=True,
    group_size=0,  # 0 = all columns at once, >0 = group size
)

# Or process in groups of 5 columns
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_group_prompting=True,
    group_size=5,
)
```

#### Batch Processing Mode (Local LLM Only)

For local LLMs, use batch processing for efficient GPU utilization. **Only available for local LLMs:**

```python
# Batch processing mode (Local LLM only)
semantic_profile = autoddg.analyze_semantics(
    dataframe,
    use_batch_processing=True,
    batch_size=32,  # Number of columns to process per batch
)
```

**Important Notes:**
- Multi-threading is only available for OpenAI API clients
- Batch processing is only available for local LLMs
- Group-prompting works with both API and local LLMs
- Batch processing takes precedence over other modes if enabled

### Describing a Frame in One Call and Reviewing the Results

`describe_dataframe` runs the whole pipeline (profile, sample, topic, semantic profile,
description, search expansion) and returns a `DatasetDescription` that keeps every intermediate
result:

```python
import json
from autoddg import AutoDDG, DescriptionReport, check_description

record = autoddg.describe_dataframe(
    df,
    title="NYC Parks drinking fountains",
    original_description=None,  # an existing description, if any, informs the topic
    semantic_options={"use_group_prompting": True},
)
print(record.description)
json.dump(record.to_dict(), open("fountains.json", "w"))  # DatasetDescription.from_dict reads it back
```

`check_description` looks up every number of a description in the dataset's profile (row and
column counts, distinct counts, extremes, means, missing-value percentages, dates, column names)
and marks it found, within 2%, or not found:

```python
for check in check_description(record):
    print(check.text, check.status, check.source)
# 3,619 match row count: 3,619
```

`DescriptionReport` renders a batch of records as one standalone HTML page for review: each
generated description next to its original one, numbers highlighted by their check, and the
profile, semantic profile, topic and prompt behind each description:

```python
DescriptionReport(records, title="Descriptions").save("descriptions.html")
```

### Quick Jupyter Notebook Start

For a much better introduction, we **highly recommend** starting with the [quick_start notebook with an example dataset](./examples/quick_start.ipynb).

---

## How to Cite

If you use `AutoDDG` in your research, please cite our work:

```bibtex
@article{autoddg-sigmod2026,
Author = {Haoxiang Zhang and Yurong Liu and Wei-Lun Hung and Aécio Santos and Juliana Freire},
Title = {AutoDDG: Automated Dataset Description Generation using Large Language Models},
Journal = {Proceedings of the ACM on Management of Data},
volume = {4},
number = {1},
articleno = {12},
numpages = {27},
url = {https://doi.org/10.1145/3786626},
doi = {10.1145/3786626},
Year = {2026}
}
```

A preprint of the paper is available on arxiv: https://arxiv.org/abs/2502.01050
```bibtex
@misc{2502.01050,
Author = {Haoxiang Zhang and Yurong Liu and Wei-Lun Hung and Aécio Santos and Juliana Freire},
Title = {AutoDDG: Automated Dataset Description Generation using Large Language Models},
Year = {2025},
Eprint = {arXiv:2502.01050},
}
```

---

## License

`AutoDDG` is released under the [Apache License 2.0](./LICENSE).
