# ParleML

The enterprise-grade ML platform, built to be driven by AI agents and complete without one: every
step can be done by hand, in the app or in Python. Free, including commercial use.

For data scientists and ML teams: everything from a raw table to a model you can defend. Measured
feature engineering, eight kinds of ML problem, explanations tested on unseen rows, model cards
mapped to regulation. It runs in one container on your own machine or servers, even offline, with
no telemetry.

This repository holds the benchmark scripts and is where you report bugs, ask questions, suggest
features and read the release notes. ParleML itself ships as a container image and as Python packages.

## Get it

```bash
docker run -d --name parleml -p 127.0.0.1:8000:8000 -e PARLEML_OPEN_MODE_AGENT_ADMIN=true -v parleml-data:/app/data_root ghcr.io/parleml/parleml:0.9.0
```

Then open http://localhost:8000. You need Docker and about 8 GB of free memory.
[Run ParleML](https://parleml.com/help/get-started/install/) covers Apple silicon, the extended
image (Claude Code, Cursor, extra libraries) and upgrades.

Three ways to use it:

- **Run it yourself.** The command above, then
  [a first model](https://parleml.com/help/get-started/first-model/) trained and explained in about
  ten minutes. No agent needed.
- **Let an agent drive.** Codex, Claude Code, Gemini CLI or a local model builds, checks and
  explains the model. You make every important decision
  ([work with an agent](https://parleml.com/help/get-started/first-agent-session/)).
- **Use the libraries in your own code.** `pip install parleml-fe`: the feature engineering as a
  scikit-learn transformer, for the models you already train. The modelling engine and the
  interpretation are pip packages too.

| Artefact | Where |
| --- | --- |
| Image | [`ghcr.io/parleml/parleml`](https://github.com/orgs/parleml/packages/container/package/parleml) (`linux/amd64`) |
| Python packages | [`parleml-fe`](https://pypi.org/project/parleml-fe/), [`parleml-ml4`](https://pypi.org/project/parleml-ml4/) (the modelling engine) and [`parleml-mli`](https://pypi.org/project/parleml-mli/) (the interpretation) on PyPI: Python 3.11 to 3.13 on Windows and Linux (x86-64); `parleml-fe` also on a Mac with Apple silicon |
| Documentation | https://parleml.com/help/ |
| Release notes | [Releases](https://github.com/parleml/parleml/releases) |
| Benchmarks you can rerun | [`benchmarks/`](benchmarks/) |

## What it does

**Proven engines underneath. Our own methods where they stop.** ParleML uses the best open-source
ML as it is (AutoGluon, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna, TabICL, Chronos, SHAP),
builds what none of it provides, and joins it all into one auditable process.

- **Eight kinds of ML problem, five beyond AutoGluon:** classification, regression and forecasting,
  plus ranking, recommendation, basket rules, clustering and anomaly detection, which AutoGluon
  doesn't do. Every one of them explained.
- **parleml-fe: our own feature engineering, in every model.** Also a pip library of its own:
  `pip install parleml-fe` gives your own model the same feature engineering as a scikit-learn
  transformer. The benchmarks compare it with AutoGluon's TabPrep in front of the same models
  ([the library and its results](https://parleml.com/fe/)).
- **Text, codes and many tables:** four kinds of text column, each with its own encoder; features
  from what a column means (email, IP, URL, phone, card, IBAN, address, structured codes); a
  knowledge base and recipes that build one training table from your files and databases.
- **Explanations you can defend:** three rule engines, every rule shown with its Train and Test
  results; archetypes; SHAP, PDP, ICE, ALE, surrogates, an error tree and a trust summary; checks
  for leakage, the no-skill floor and signal before you spend compute.
- **Regulated work:** scorecards, glass-box and monotonic models, and AutoDoc model cards mapped to
  the EU AI Act, SR 11-7, PRA SS1/23 and NIST AI RMF.
- **The agent layer:** Codex, Gemini CLI or a local model run whole sessions (frame, build,
  challenge, release), and Claude Code and Cursor too, with the extended image, on your own
  subscription. Decisions go to people, on record. An MCP server and skills bring ParleML into your
  own agent.
- **Release and export:** registry, release records, Python scoring packages, REST scoring, MLflow
  and Treelite.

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
