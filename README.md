# ParleML

The enterprise-grade ML platform, built to be driven by AI agents and complete without one: every
step can be done by hand, in the app or in Python. Free, including commercial use.

For data scientists and ML teams: everything from a raw table to a model you can defend. Measured
feature engineering, eight kinds of ML problem, explanations tested on unseen rows, model cards
mapped to regulation. It runs in one container on your own machine or servers, even offline, with
no telemetry.

Prefer to watch?

- [What ParleML is](https://youtu.be/g5B96hcg_pw), 6 minutes
- [Install ParleML in four steps](https://youtu.be/ldG4Kjl7Tac), 2 minutes

This repository holds the benchmark scripts and is where you report bugs, ask questions, suggest
features and read the release notes. ParleML itself ships as a container image and as Python packages.

## Get it

```bash
docker run -d --name parleml -p 127.0.0.1:8000:8000 -e PARLEML_OPEN_MODE_AGENT_ADMIN=true -v parleml-data:/app/data_root ghcr.io/parleml/parleml:0.9.2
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
  scikit-learn transformer, for the models you already train. `pip install parleml-mli`: those
  models explained ([parleml-mli](https://parleml.com/mli/)). The modelling engine is a pip
  package too.

| Artefact | Where |
| --- | --- |
| Image | [`ghcr.io/parleml/parleml`](https://github.com/orgs/parleml/packages/container/package/parleml) (`linux/amd64`) |
| Python packages | [`parleml-fe`](https://pypi.org/project/parleml-fe/), [`parleml-ml4`](https://pypi.org/project/parleml-ml4/) (the modelling engine) and [`parleml-mli`](https://pypi.org/project/parleml-mli/) (the interpretation) on PyPI: Python 3.11 to 3.13 on Windows and Linux (x86-64) and on a Mac with Apple silicon |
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
- **parleml-fe: our own feature engineering, in ParleML's standard templates.** Also a pip library of its own:
  `pip install parleml-fe` gives your own model the same feature engineering as a scikit-learn
  transformer. On 24 public datasets the same stock model has a 2.6% to 16.0% lower error with it
  than on its raw columns, and it is ahead of AutoGluon's TabPrep on average in every model
  family, clearly so in 6 of 7, from about 23 times fewer columns (measured in December 2026;
  [the library and its results](https://parleml.com/fe/), [rerun it](benchmarks/)).
- **Text, codes and many tables:** four kinds of text column, each with its own encoder; features
  from what a column means (email, IP, URL, phone, card, IBAN, address, structured codes); a
  knowledge base and recipes that build one training table from your files and databases.
- **Explanations you can defend:** archetypes, the kinds of case inside a class; rules read out of
  the model, every one with its Train and Test results and a verdict; SHAP, PDP, ICE, ALE,
  surrogates, the model's own trees drawn, an error tree and nine trust signals; checks for
  leakage, the no-skill floor and signal before you spend compute.
- **parleml-mli: the interpretation, for a model trained anywhere.** Also a pip library of its own,
  and in the app a model file trained elsewhere is imported and read in the same pages. A public
  script explains nine model families with it and measures the result
  ([the library, question by question](https://parleml.com/mli/)).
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
