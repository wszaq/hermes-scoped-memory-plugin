# Vendored mem0 base provider

Source: https://github.com/mem0ai/mem0, commit 43849c6e9d4d773b83a8144b6373aedc67241a5d,
folder integrations/hermes-plugin-mem0 (plugin v1.3.0, the Hermes plugin-catalog entry for mem0).
License: see the exact upstream [LICENSE](LICENSE). It includes Apache 2.0 and the Nous Research MIT notice.

Hermes v0.21.6 removed its bundled mem0 provider (upstream commit 781334eea4). scoped_mem0 subclasses it,
so the four runtime files are copied here unchanged. _setup.py (setup wizard), plugin.yaml and
pyproject.toml are not copied. Do not edit these files: update them from a new upstream commit.

sha256:
```
af4ff6fd62b8109a92550fb34040cedbc89e8b717d43e2e28727f5193f783e26  __init__.py
224b93ac74210c706fd7f6f82ea2ae28367e7b3e548449b66d38248fa0503662  _backend.py
3d1803334f7c76b74ca1a033a6d9c0df54e2c1b980629d489c1090c5966a59e5  _openai_llm.py
ac0450b7d07ce88d2ef7c19a64f3d4c45a7743fe7d1643dec8ec661d7b439ad9  _oss_providers.py
```
