"""
Build REAL hourly carbon-intensity data for the benchmark without any account or API key.

Source: the open dataset published with the paper
    Wiesner et al., "Let's Wait Awhile: How Temporal Workload Shifting Can Reduce Carbon Emissions
    in the Cloud", ACM/IFIP Middleware 2021  --  https://github.com/dos-group/lets-wait-awhile
It holds carbon intensity (gCO2/kWh) for Great Britain, Germany, France (generation data from the ENTSO-E
Transparency Platform) and California (CAISO) for the year 2020 (+-10 days), derived from the production mix
with IPCC life-cycle emission factors. Please CITE THE PAPER and the data sources (ENTSO-E, CAISO) in your report.
The repository ships no LICENSE file, so link to it instead of re-hosting the CSVs in your own public repo.

Mapping (region labels in the code are scenario names, NOT geography):
    DC_EU   <- Great Britain   (default; --eu gb|fr|ger)
    DC_US   <- California      (default; --us cal)
    DC_ASIA <- Germany         (default; --asia ger|cal|gb)  -> the highest-carbon grid of the set
California's timestamps look like LOCAL time (solar minimum at 11:00), so they are converted from
--cal-tz (default America/Los_Angeles) to UTC; the script prints each region's cleanest hour of day so you can
sanity-check the alignment.

    python -m src.evaluation.fetch_real_carbon --start 2020-06-01 --days 14 --out data/carbon_hourly.csv
    python -m src.evaluation.fetch_real_carbon --start 2020-12-01 --days 14 --out data/carbon_hourly_winter.csv
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://raw.githubusercontent.com/dos-group/lets-wait-awhile/master/data/{}_ci.csv"
CODES = {"gb": "gb", "ger": "ger", "fr": "fr", "cal": "cal"}


def get_series(code, raw_dir: Path, tz_local=None) -> pd.Series:
    raw_dir.mkdir(parents=True, exist_ok=True)
    f = raw_dir / f"{code}_ci.csv"
    if not f.exists():
        print(f"downloading {BASE.format(code)}")
        urllib.request.urlretrieve(BASE.format(code), f)
    df = pd.read_csv(f, parse_dates=["Time"]).drop_duplicates("Time").set_index("Time")
    idx = df.index
    if tz_local:
        idx = idx.tz_localize(tz_local, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    else:
        idx = idx.tz_localize("UTC")
    s = pd.Series(df["Carbon Intensity"].values, index=idx)
    s = s[s.index.notna()]
    return s.resample("1h").mean().interpolate(limit=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-06-01", help="first day (UTC) of the window, between 2020-01-01 and 2020-12-15")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--eu", default="gb", choices=CODES)
    ap.add_argument("--us", default="cal", choices=CODES)
    ap.add_argument("--asia", default="ger", choices=CODES)
    ap.add_argument("--cal-tz", default="America/Los_Angeles")
    ap.add_argument("--raw-dir", default="data/raw_carbon")
    ap.add_argument("--out", default="data/carbon_hourly.csv")
    a = ap.parse_args()
    t0 = pd.Timestamp(a.start, tz="UTC")
    t1 = t0 + pd.Timedelta(days=a.days)
    frames = []
    for region, code in (("DC_EU", a.eu), ("DC_US", a.us), ("DC_ASIA", a.asia)):
        s = get_series(code, Path(a.raw_dir), a.cal_tz if code == "cal" else None)
        w = s[(s.index >= t0) & (s.index < t1)].dropna()
        if len(w) < 0.95 * a.days * 24:
            raise SystemExit(f"{region} ({code}): only {len(w)} of {a.days * 24} hourly values in the window")
        hod = w.groupby(w.index.hour).mean()
        print(f"{region:8s} <- {code:3s}: mean {w.mean():5.0f}  min {w.min():4.0f}  max {w.max():4.0f} gCO2/kWh | "
              f"cleanest hour (UTC) {int(hod.idxmin()):02d}:00, dirtiest {int(hod.idxmax()):02d}:00")
        frames.append(pd.DataFrame({"region": region, "timestamp": w.index.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                    "carbon_intensity": w.values.round(2)}))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(out, index=False)
    out.with_name(out.stem + "_ATTRIBUTION.txt").write_text(
        "Carbon-intensity series from the open dataset of Wiesner et al., 'Let's Wait Awhile: How Temporal Workload "
        "Shifting Can Reduce Carbon Emissions in the Cloud', Middleware 2021 (github.com/dos-group/lets-wait-awhile).\n"
        "Underlying generation data: ENTSO-E Transparency Platform (Great Britain, Germany, France) and CAISO "
        "(California); carbon intensity derived with IPCC emission factors by the dataset authors.\n"
        f"Window: {a.start} + {a.days} days (UTC), hourly means. Mapping: DC_EU={a.eu}, DC_US={a.us}, DC_ASIA={a.asia}.\n")
    print("wrote", out)


if __name__ == "__main__":
    main()