# Third-party notices

The first-party source uses MIT. Four vendored Python files in [the Mem0 base provider](plugin/scoped_mem0/_mem0_base) come from [Mem0 commit 43849c6](https://github.com/mem0ai/mem0/tree/43849c6e9d4d773b83a8144b6373aedc67241a5d/integrations/hermes-plugin-mem0).

The upstream [license file](plugin/scoped_mem0/_mem0_base/LICENSE) is included in full. It contains Apache 2.0 for Mem0 contributions and the full MIT license and copyright notice for code from Nous Research. The four files match the upstream bytes. See the [upstream pin and hashes](plugin/scoped_mem0/_mem0_base/NOTICE.md).

The host supplies Hermes Agent and the plugin manager installs the runtime dependencies from the [manifest](plugin/scoped_mem0/plugin.yaml).
