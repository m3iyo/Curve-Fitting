#!/usr/bin/env python3
# excel_rename_to_csv.py
# Read a sheet from XLSX, ignore original headers, assign clean names by position, write CSV.

import argparse
from pathlib import Path
import pandas as pd

SHORT = [
    "region",             # 0
    "region_code",        # 1
    "province",           # 2
    "province_code",      # 3
    "thresh_2015",        # 4
    "thresh_2018",        # 5
    "pov_rate_2015",      # 6
    "pov_rate_2018",      # 7
    "pov_cv_2015",        # 8
    "pov_cv_2018",        # 9
    "pov_se_2015",        # 10
    "pov_se_2018",        # 11
    "pov_ci15_lo",        # 12
    "pov_ci15_hi",        # 13
    "pov_ci18_lo",        # 14
    "pov_ci18_hi",        # 15
    "poor_pop_2015k",     # 16
    "poor_pop_2018k",     # 17
    "poor_pop_cv_2015",   # 18
    "poor_pop_cv_2018",   # 19
    "poor_pop_se_2015",   # 20
    "poor_pop_se_2018",   # 21
    "poor_pop_ci15_lo",   # 22
    "poor_pop_ci15_hi",   # 23
    "poor_pop_ci18_lo",   # 24
    "poor_pop_ci18_hi",   # 25
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", required=True, help="Input Excel file (e.g., sae.xlsx)")
    ap.add_argument("--sheet", required=True, help="Sheet name OR 0-based index (e.g., province or 0)")
    ap.add_argument("--csv", required=True, help="Output CSV filename (e.g., province_clean.csv)")
    ap.add_argument("--header-row", type=int, default=None,
                    help="0-based header row to use from Excel. "
                         "If you pass this, we'll *use that row as data* and then overwrite names anyway.")
    args = ap.parse_args()

    # Load sheet
    sheet = args.sheet
    try:
        sheet = int(sheet)
    except ValueError:
        pass

    # If the sheet has a title row above the real headers, set header=None to read raw values
    # We’ll overwrite column names anyway.
    read_kwargs = {"sheet_name": sheet}
    if args.header_row is None:
        read_kwargs["header"] = None  # read all rows as data, no header
    else:
        read_kwargs["header"] = args.header_row

    df = pd.read_excel(args.xlsx, **read_kwargs)

    # If there are top title rows, keep rows starting from where the first col looks like 'Region'
    if args.header_row is None:
        # Try to find the row that contains 'Region' in the first column
        mask = df.iloc[:,0].astype(str).str.contains(r"^\s*Region\s*$", case=False, na=False)
        if mask.any():
            start = mask.idxmax()
            df = df.iloc[start+1:].reset_index(drop=True)  # data starts after that header row
        # else: leave as-is

    # Keep first 26 columns (0..25) and set short names
    df = df.iloc[:, :len(SHORT)].copy()
    df.columns = SHORT[:df.shape[1]]

    # Strip all-string columns of whitespace
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype(str).str.replace("\xa0"," ", regex=False).str.strip()

    # Try to coerce numeric columns (everything except the first 4 id/name cols)
    for c in df.columns[4:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    out = Path(args.csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    print(f"Saved {out.resolve()} with {df.shape[1]} columns:")
    print(", ".join(df.columns))

if __name__ == "__main__":
    main()
