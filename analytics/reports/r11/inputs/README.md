# R11 measurement input archive

This archive preserves the small raw inputs underlying the R11 operation-regression study:

- `operator_profiles/`: 88 Pi timing JSON records and their 88 top-level operation CSVs from the
  earlier R7 timing collection. These are the original inputs, not newly acquired R11 vision data.
- `swiglu/`: the 108 new training and 36 new reserved-test records, including all timed samples,
  endpoint clock/thermal/fan/throttle checks, geometry and source/protocol identity.
- `manifest.json`: byte sizes, SHA-256 hashes and paths relative to the study's data root.

Files are copied byte-for-byte from the lab dataset. Original path-specific source/input manifests,
frozen predictions, the test score marker and acceptance decisions remain unchanged. The test
records are now public observed data; they cannot serve as untouched confirmation for a later model.

Restore the archive from `analytics/` using:

```bash
uv run --frozen python scripts/r11_restore_inputs.py
```

The default destination is `~/pi-power-data`. Existing identical files are checked and retained;
different existing files cause an error before restoration writes any file. An alternate destination
can be supplied with `--data-root /path/to/data`; the original study/report driver expects the default.

NUC structural graphs and previously observed whole-network tables are already committed under
[`../`](../) and [`../../r10/`](../../r10/). Full Monsoon sample streams, model weights and other
large lab datasets remain external. This archive enables auditing the operation labels and rebuilding
the R11 report from committed predictions without contacting the Pi or starting a lab measurement.

For the scientific scope and reproduction limits, read the [R11 report](../report.md) and
[execution notes](../execution_notes.md).
