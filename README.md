# ParleML

A free AutoML platform, including commercial use, built to be driven by AI agents. It runs in
one container on your own machine or servers, with no telemetry.

This repository holds no code. It's where you report bugs, ask questions, suggest features and
read the release notes. ParleML itself ships as a container image and as Python packages.

## Get it

```bash
docker run -d --name parleml -p 127.0.0.1:8000:8000 -e PARLEML_OPEN_MODE_AGENT_ADMIN=true -v parleml-data:/app/data_root ghcr.io/parleml/parleml:0.9.0
```

Then open http://localhost:8000. You need Docker and about 8 GB of free memory.
[Run ParleML](https://parleml.com/help/get-started/install/) covers Apple silicon, the extended
image (Claude Code, Cursor, extra libraries) and upgrades.

| Artefact | Where |
| --- | --- |
| Image | [`ghcr.io/parleml/parleml`](https://github.com/orgs/parleml/packages/container/package/parleml) (`linux/amd64`) |
| Python packages | [`parleml-fe`](https://pypi.org/project/parleml-fe/), [`parleml-ml4`](https://pypi.org/project/parleml-ml4/) and [`parleml-mli`](https://pypi.org/project/parleml-mli/) on PyPI |
| Documentation | https://parleml.com/help/ |
| Release notes | [Releases](https://github.com/parleml/parleml/releases) |
| Benchmarks you can rerun | [`benchmarks/`](benchmarks/) |

## What it does

- **Eight kinds of ML problem:** classification, regression, forecasting, ranking,
  recommendation, basket rules, clustering and anomaly detection.
- **Modelling** on AutoGluon, with ParleML's feature engineering, text columns, foundation models
  and regulated templates (scorecards, glass-box and monotonic models).
- **Feature engineering for any model:** `pip install parleml-fe` gives your own model ParleML's feature
  engineering as a scikit-learn transformer, on honest folds you name. The benchmarks compare it with AutoGluon's
  TabPrep in front of the same models ([parleml-fe guide](https://parleml.com/help/fe/)).
- **Interpretation:** SHAP, PDP, ICE, ALE, surrogates, what-if, if-then rules, a trust summary and
  a model card.
- **Agents:** Codex, Gemini CLI, Claude Code or Cursor run whole ML sessions inside ParleML on
  your own subscription, and people answer the decisions. An MCP server and skills bring ParleML
  into your own agent.
- **Release and export:** approval records, Python scoring packages, REST scoring, MLflow and
  Treelite.

[Why ParleML](https://parleml.com/help/why-parleml/) has the full picture and
[How it compares](https://parleml.com/compare/) sets it beside other platforms.

## Get help, give feedback

| You want to… | Go to |
| --- | --- |
| Report a bug | [New issue → Bug report](https://github.com/parleml/parleml/issues/new?template=bug_report.yml) |
| Suggest a feature | [New issue → Feature request](https://github.com/parleml/parleml/issues/new?template=feature_request.yml) |
| Ask a question, share what you built | [Discussions](https://github.com/parleml/parleml/discussions) |
| Report a security problem | Privately, as [SECURITY.md](SECURITY.md) explains. Never in a public issue |
| Anything else | [support@parleml.com](mailto:support@parleml.com) |

## Licence

Free to use, including commercial use, under the
[ParleML terms of use](https://parleml.com/legal/LICENSE.txt). ParleML is not open source. It's
built on open-source software, and every artefact ships those notices
([licences and notices](https://parleml.com/legal/)). The benchmark scripts in [benchmarks](benchmarks) are under the
MIT licence.
