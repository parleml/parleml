# Security

## Report a vulnerability

Report security problems **privately**, never in a public issue or discussion:

- on this repository: **Security → Report a vulnerability** (GitHub's private reporting), or
- by email to [support@parleml.com](mailto:support@parleml.com), with "Security" in the subject.

Tell us the ParleML version (**Help → About → Copy versions** in the app, or
`pip show parleml-ml4 parleml-fe parleml-mli` for the Python packages), what you did, what happened, and
what an attacker could gain. We'll confirm we received it within a few working days, keep you
informed, and credit you in the release notes if you'd like.

## Supported versions

Fixes go into the latest release. ParleML is in alpha: upgrade to the newest image to get them.

## What ParleML does with your data

ParleML runs entirely in your own container and sends no telemetry. Agent sessions use your own
subscription, API key or local model. ParleML never asks for your provider password: you sign
in with the provider's own tool. [Privacy](https://parleml.com/help/legal/privacy/) has the details.
