# Fictional workshop

Run `python eval/run_eval.py --demo` from the repository root with the Hermes Python environment.

Mira stores a preference for a blue notebook in the workshop profile. Leo stores a preference for a green notebook in the same profile. An operator records the workshop’s supply location as a shared fact. Mira stores a separate astronomy notebook preference in the observatory profile.

| Viewer | Visible notebook facts |
| --- | --- |
| Mira in workshop | Her blue notebook and the shared workshop supply location |
| Leo in workshop | His green notebook and the shared workshop supply location |
| Mira in observatory | Her astronomy notebook |

The example uses a fake store and generates fresh IDs in each run. It does not read gateway or profile data.
