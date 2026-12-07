"""The R8 peripheral table: the frozen R7 camera and radio rows plus the Block 1d units, one csv the R8 freeze prices missions from.

Why it exists: R7's table (reports/r7/peripheral_power.csv) holds camera at 5 / 15 / 30 fps at 1500 and 2400 MHz and radio idle and
tx at 1 / 5 / 20 Mbit/s at 2400 MHz only. `mission.compose` matches a camera or radio phase exactly on kind, fps or mode + mbps, and
cpu_mhz, so the pre-registered missions M4B, M4V, M4C and G6 (camera fps 5 and radio tx 5 at 2000 MHz, radio tx 5 at 1500 MHz) were
refused with "no peripheral data". Block 1d (host/matrix_r8.py groups r8p and r8p-radio) measures the three missing units, two
repeats each, before the freeze; this module turns those cells into rows exactly as R7 did (`peripheral.cell_rows`, `repro`,
`build_table`) and appends them to the R7 rows without touching them. Nothing here fits a model.

`python cli.py r8 peripheral [--out DIR]` writes `peripheral_cells_r8.csv`, `peripheral_repro_r8.csv` and `peripheral_power_r8.csv`
(`r8freeze.PERIPHERAL_CSV`)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import data
import lockbox as lb
import peripheral
import qc
import r7
import r8
import r8data

NAN = float("nan")
# (kind, fps, mode, mbps, cpu_mhz) in peripheral.UNIT_KEYS order; NaN where `peripheral.cell_rows` puts NaN (a camera has no mode or
# mbps, a radio no fps)
R8P_UNITS = (
    ("camera", 5.0, NAN, NAN, 2000),
    ("radio", NAN, "tx", 5.0, 2000),
    ("radio", NAN, "tx", 5.0, 1500),
    ("radio", NAN, "idle", 0.0, 2000),          # radio idle (associated): the P7-5 Wi-Fi association delta at 2000 / 1500 MHz
    ("radio", NAN, "idle", 0.0, 1500),
)
PREFIX = "r8p_"
R7_PERIPHERAL_CSV = r7.OUT / "peripheral_power.csv"


def _norm(key) -> tuple:
    """A unit key with NaN as None, so keys compare and hash."""
    return tuple(None if pd.isna(v) else (float(v) if isinstance(v, (int, float)) else v) for v in key)


def r8p_qc_primary(cat: pd.DataFrame, der: pd.DataFrame) -> set[str]:
    """QC-primary r8p cell ids: `qc.run_qc` over the r8p rows with the R7 known labels (as `r7.qc_v7` does for the r7p cells, which
    get no special camera or radio treatment there) and as `r8data.r8_qc_primary` does for its new sources, minus the committed
    exclusions."""
    sub = cat[cat["source"].isin(r8data.PERIPHERAL_SOURCES_R8)].reset_index(drop=True)
    if sub.empty:
        return set()
    q = qc.run_qc(sub, der, qc.bounds_from_cfg(), known=qc.R7_KNOWN)
    return set(q.loc[q["primary"].astype(bool), "cell_id"]) - r8data._excluded_ids()


def peripheral_rows_r8(cat: pd.DataFrame | None = None, der: pd.DataFrame | None = None) -> pd.DataFrame:
    """`peripheral.cell_rows` over the catalogue's r8p cells with the r8p QC. LockboxError when a non-excluded id of
    `r8data.R8P_CELL_IDS` is missing (no freeze on incomplete packaging) or the catalogue holds an r8p cell outside it."""
    if cat is None:
        cat = data.catalogue()
    if der is None:
        import derive
        der = derive.derive_all(cat, cache=True)
    cells = cat[cat["source"].isin(r8data.PERIPHERAL_SOURCES_R8)].reset_index(drop=True)
    have, want = set(cells["cell_id"]), set(r8data.R8P_CELL_IDS)
    extra = sorted(have - want)
    if extra:
        raise lb.LockboxError(f"the catalogue holds r8p cells outside the Block 1d plan: {extra}")
    missing = sorted(want - have - r8data._excluded_ids())
    if missing:
        raise lb.LockboxError(f"Block 1d cells are missing from the catalogue (the freeze needs complete packaging): {missing}")
    ok = r8p_qc_primary(cat, der)
    qcf = pd.DataFrame({"cell_id": cells["cell_id"], "primary": cells["cell_id"].isin(ok)})
    return peripheral.cell_rows(cells, qcf)


def build_peripheral_r8(rows: pd.DataFrame, r7_table: pd.DataFrame) -> pd.DataFrame:
    """The R7 rows unchanged, then the Block 1d units' rows (`peripheral.build_table`) with the R7 table's columns. LockboxError when
    a unit is already in the R7 table, a unit is not one of `R8P_UNITS`, or a cell id does not start with `r8p_`. A unit that is not
    reproducible stays with its widened band and reproducible False; a unit with no passing cell is absent."""
    bad = sorted(c for c in rows["cell_id"] if not str(c).startswith(PREFIX))
    if bad:
        raise lb.LockboxError(f"cell ids that do not start with {PREFIX!r}: {bad}")
    allowed = {_norm(u) for u in R8P_UNITS}
    mine = {_norm(k) for k in map(tuple, rows[peripheral.UNIT_KEYS].itertuples(index=False))}
    have = {_norm(k) for k in map(tuple, r7_table[peripheral.UNIT_KEYS].itertuples(index=False))}
    dup = sorted(mine & have, key=str)
    if dup:
        raise lb.LockboxError(f"units already in the R7 table: {dup}")
    foreign = sorted(mine - allowed, key=str)
    if foreign:
        raise lb.LockboxError(f"units that are not a Block 1d unit: {foreign}")
    new = peripheral.build_table(rows, peripheral.repro(rows))
    lacking = [c for c in r7_table.columns if c not in new.columns]
    if lacking and len(new):
        raise lb.LockboxError(f"the new rows lack R7 table columns {lacking}")
    new = new[list(r7_table.columns)] if len(new) else new.reindex(columns=list(r7_table.columns))
    return pd.concat([r7_table, new], ignore_index=True)


def cmd_peripheral(args) -> int:
    """`cli.py r8 peripheral --out DIR`: build the R8 peripheral table from the packaged r8p cells and print one line per new unit."""
    r8.check_prereg()
    out = Path(args.out)
    rows = peripheral_rows_r8()
    rp = peripheral.repro(rows)
    r7_table = pd.read_csv(R7_PERIPHERAL_CSV)
    table = build_peripheral_r8(rows, r7_table)
    out.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out / "peripheral_cells_r8.csv", index=False)
    rp.to_csv(out / "peripheral_repro_r8.csv", index=False)
    table.to_csv(out / "peripheral_power_r8.csv", index=False)
    tn = table.iloc[len(r7_table):]
    pw = {_norm(k): float(p) for k, p in zip(map(tuple, tn[peripheral.UNIT_KEYS].itertuples(index=False)), tn["P_W"])}
    for _, u in rp.iterrows():
        k = _norm(u[peripheral.UNIT_KEYS])
        print(f"{u['kind']} fps={u['fps']} mode={u['mode']} mbps={u['mbps']} {u['cpu_mhz']} MHz: P_W {pw.get(k, NAN):.4f}, "
              f"rel_range {u['rel_range']:.4f}, n_pass {u['n_pass']}, reproducible {bool(u['reproducible'])}")
    print(f"-> {out}")
    return 0
