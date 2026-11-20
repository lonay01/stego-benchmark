# Neural fast resume

This overlay resumes the existing neural run without auditing completed PNGs again.
It does not change the frozen source archive, models, weights, payloads, attacks,
seeds, batch size, result files or the digital experiment.

## Reuse contract

- Read the saved `cases.json` and `coverage.json` once per method. Check run-bound
  case keys and exact image/message/mode coverage in memory.
- Skip a complete method only when its status, counts and report artifacts agree.
  A five-image canary does not satisfy a hundred-image selection.
- Do not reopen completed PNGs, scan individual result records, rebuild completed
  method tables, or delete that method's remaining temporary files during fast skip.
- Reuse a complete-size case index for an unfinished method. Methods without a
  suitable index still use the original collection code once.
- Leave the original individual-result resume, package checks and durable commits
  enabled for pending work. A final report still uses the original aggregation.

This mode explicitly trusts the existing completion summaries. It is **not** a
fresh audit of every saved result or of externally modified/deleted PNGs. The small
checks cannot prove that a previously committed result was not subsequently edited.
Plans are written to `_repairs/neural-fast-resume-v1/plans/` for provenance.

## RivaGAN I/O

Geometry and Clean use the same original-byte cache on local SSD. Every carrier
used for new work must match its saved SHA-256. Transient source read failures get
four attempts; persistent absence and corrupt data remain errors, never replacement
images. Existing Clean/resize controls are reused in the preflight stage only.
Each new attack decoder session retains the original strict Clean replay.

## Running

Open `COCO_Neural_Channel_FAST_RESUME.ipynb` on the same A100 environment, mount the
same Drive and run cells in order. Keep the bank/output paths, `N_IMAGES=100`,
`GPU_BATCH_SIZE=4`, and the existing execution settings. Do not run two controllers.
The same frozen source ZIP on Drive is reused. No new download/upload is required
unless that saved archive is absent. `FAST SKIP`, `FAST INDEX`, and `RESUME PLAN`
show what is trusted and which method will run next.

Local validation uses synthetic CPU tests, not substitute GPU measurements.
