# InvisMark carrier-read recovery

## Observed failure

The 100-image neural run stopped in InvisMark's Clean/resize controls while
opening `invismark/matched_42/000000274708_m04.png` through the Colab Drive mount.
Drive still lists the PNG in the expected folder (287,232 bytes, last modified
2026-10-01). Its saved attack manifest expects SHA-256
`368da763da8582a76d77aa3113461bd6624f06c347fe5de85e53eec81e3c6b1f`.
File existence alone does not establish a byte match: runtime validation remains
mandatory.

Geometry preparation already copies each original carrier, byte for byte, into
`slot/tmp/neural-inputs/<case-id>.png`. The old Clean check nevertheless reopened
the Drive source. The repair reuses that original cache for InvisMark only.

## Scope

- Verify the cache against the saved carrier SHA-256 on every Clean replay.
- If absent, copy the original source bytes; allow at most four source reads for
  transient filesystem errors, including ENOENT, within the session budget.
- Fail on persistent absence, checksum mismatch, blind-metadata violations or
  a changed Clean result. Do not regenerate, re-encode or substitute carriers.
- Delegate to the original Clean function and previous repair entry points.
  Weights, payloads, geometry, attacks, comparisons and existing results are not
  changed. Other methods do not use the new carrier lookup.
- Keep the frozen release ZIP unchanged. Install the new overlay beside it.
  Propagate all three overlay checksums into isolated worker environments.
- Write one repair receipt under
  `OUTPUT_ROOT/_repairs/invismark-carrier-cache-v1/repair.json`.

The saved source notebook is the build input. The builder preserves its settings
(including the live 100-image selection, batch size 4 and 50-hour budget), all
existing outputs and all original cells except three entry-point names. It adds
two cells after the VideoSeal repair. Old displayed outputs are historical until
their cells run again.

## Build and verify

From this directory's parent (`neural-channel`), using the existing CPU test
environment with the frozen release's test dependencies:

```text
python validate_invismark_io_fix.py --original /path/to/original-notebook.ipynb
```

The validator builds `dist/COCO_Neural_Channel_INVISMARK_IO_FIX.ipynb`, validates
its schema and every code cell, extracts the immutable release to a temporary
directory, installs the three overlays, and runs the existing and new offline
tests. The adjacent validation JSON records hashes, test results and limitations.
Synthetic decoder fixtures test recovery mechanics, not model accuracy. CUDA and
official-weight inference still require acceptance in the user's Colab runtime.

## Resume

Use the same bank and results directories and the same saved GPU/batch profile.
Run notebook cells in order in a runtime without another active benchmark.
Reconnect Drive if prompted. Do not delete results, execution identities or
pending attack archives. The controller resumes its existing completion checks;
this patch does not alter those checks or claim to make all startup verification
instantaneous.
