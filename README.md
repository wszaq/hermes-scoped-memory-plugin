# Hermes Scoped Memory

## Overview

Hermes Scoped Memory is a memory provider for Hermes Agent. It uses Mem0 OSS to keep private facts separate for each sender and Hermes profile. An operator can add shared facts to a profile.

For example, Mira and Leo can both use a workshop profile. Mira can recall her own preferences and workshop instructions. Leo can recall his preferences and the same workshop instructions. A separate observatory profile has its own entries.

## Quick start

Run the fictional workshop demo with Python from a Hermes installation. The demo uses an in-memory store and makes no service calls.

```sh
python eval/run_eval.py --demo
```

If your Python cannot import Hermes modules, put your Hermes source directory on `PYTHONPATH` and use its Python environment. For a test with an upstream checkout, see [Testing](#testing).

## Installation

The preview targets [Hermes Agent v1.0.2](https://github.com/NousResearch/hermes-agent/tree/v1.0.2). Use a new Hermes profile with a trusted gateway. A live setup needs PostgreSQL with pgvector and Ollama with `nomic-embed-text`.

From the repository root, copy the plugin into the profile’s plugin directory.

```sh
hermes_home="${HERMES_HOME:-$HOME/.hermes}"
mkdir -p "$hermes_home/plugins"
cp -R plugin/scoped_mem0 "$hermes_home/plugins/"
cp examples/scoped_mem0.example.json "$hermes_home/scoped_mem0.json"
```

Use the copy command on a profile that has no existing provider config. Set a database role, host, and collection for that profile. Set `SCOPED_MEM0_PG_PASSWORD` in the Hermes runtime’s secret configuration. Keep the password out of the config file and out of Git.

Select the provider from the same Hermes home.

```sh
HERMES_HOME="$hermes_home" hermes plugins enable scoped_mem0
HERMES_HOME="$hermes_home" hermes config set memory.provider scoped_mem0
```

Restart the gateway after installation. Replace the sample allowlist entries with trusted sender IDs from your gateway. Keep the sample’s automatic extraction setting off to save facts only when explicitly requested.

## Usage

- **Save an explicit fact.** Ask Hermes to remember a lasting preference. The memory tool records it for the authenticated sender and active profile.
- **Recall a fact.** Ask about a previous preference. Recall filters private and shared facts by profile. It also checks the scope on each returned row.
- **Change or remove a fact.** The update and delete tools check both the sender and profile. Shared facts are read-only to chat users.
- **Forget a sender.** `mem0_forget_me` requires `confirm="yes"`. It removes that sender’s facts from all profiles in the current backend collection.

The plugin trusts the sender and profile metadata supplied by Hermes. Use separate collections for unrelated gateway tenants or identity domains. A sender ID from one workspace can repeat in another workspace.

The operator controls `user_aliases`. An alias intentionally joins two login identities. Use aliases only for accounts you verified belong to the same person. An explicit empty `allowed_users` list disables memory for all senders.

See [SECURITY.md](SECURITY.md) for deployment boundaries and private reporting.

## Layout

- [plugin/scoped_mem0](plugin/scoped_mem0) contains the plugin and the pinned dependency manifest.
- [examples](examples) contains a sample profile config and the fictional workshop scenario.
- [eval](eval) contains the demo and deterministic tests.

## Testing

Run the checks in the Hermes Python environment.

```sh
python eval/run_eval.py --backend fake
```

For a standalone check without a preinstalled Hermes environment, download Hermes v1.0.2 source and run the test from this repository. The command below uses a temporary dependency environment.

```sh
git clone --depth 1 --branch v1.0.2 https://github.com/NousResearch/hermes-agent.git ../hermes-agent
PYTHONPATH="../hermes-agent" uv run --no-project --python 3.14 --with ruamel.yaml --with packaging python eval/run_eval.py --backend fake
```

The fake backend checks explicit and cached memory recall, user and profile separation, shared facts, permissions, and missing identities. To run the OSS test, point the `SCOPED_MEM0_*` environment variables at a disposable pgvector and Ollama setup. Use `--backend oss` in an environment that has the plugin dependencies.

## Status

The source preview passed the deterministic tests against the Hermes v1.0.2 APIs. The tests use fictional identities and the in-memory backend. See [CONTRIBUTING.md](CONTRIBUTING.md) to rerun the checks.

## License

The first-party plugin and tests use the [MIT License](LICENSE). The vendored Mem0 provider retains its [Apache 2.0 and third-party MIT notices](plugin/scoped_mem0/_mem0_base/LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the exact upstream revision.
