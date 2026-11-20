# SepWater pip seed recovery

The 16 November run stopped in `authornight.environment.prepare`, before SepWater
inference. The October package snapshot contains `pip==26.2.1`; the new environment
was seeded with `pip==26.3`. The frozen 87-package requirements lock omits pip, which
survives `uv pip sync`. The original immutable-evidence check correctly rejected it.

The recovery adds two cells to an exact backup of the live notebook. Every original
cell, including source, settings and historical output, is preserved. It does not
alter the archived release, weights, bank, attacks, messages, or result files.

Before the unchanged runner starts, the new cell:

1. Reads the saved SepWater package list and checks the stored lock against the release.
2. Creates or reuses only `slots/sepwater/environments/sepwater`, with Python 3.10.18.
3. Syncs that existing lock, just as the original preparation does.
4. Refuses any remaining package difference other than pip. Installs pip 26.2.1
   without dependencies, then requires exact equality with the saved package list.
5. Confirms the evidence files were not modified and writes a new repair receipt
   under `_repairs/sepwater-pip-seed-v1/`. The original preparation and all its checks
   still run afterward. No metadata is relabeled to make an incompatible run pass.

Open `COCO_Neural_Channel_SEPWATER_SEED_FIX.ipynb`, connect Drive and run cells in
order, with the existing output folder. Do not run alongside another controller.
`SEPWATER SEED FIX OK` confirms the environment preflight, not GPU inference or
completion of the whole benchmark. The old error in saved output is historical.

Validation covers all code-cell syntax, notebook schema, an exact diff of original
cells, 12 CPU unit tests and reproduction of the original freeze failure/success.
These checks do not substitute for acceptance in the Colab GPU environment.
