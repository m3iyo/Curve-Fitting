#!/usr/bin/env python3
# excel_to_csv.py
# Convert one sheet from an .xlsx file to CSV.

import argparse
import pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser(description="Export a single Excel sheet to CSV.")
    ap.add_argument("--xlsx", required=True, help="Input .xlsx file")
    ap.add_argument("--sheet", default="0",
                    help="Sheet name OR 0-based index (default: 0)")
    ap.add_argument("--csv", required=True, help="Output .csv file")
    ap.add_argument("--header-row", type=int, default=None,
                    help="0-based row number containing column headers. "
                         "Example: if headers are on Excel row 3, use --header-row 2.")
    ap.add_argument("--sep", default=",", help="CSV delimiter (default ',')")
    ap.add_argument("--encoding", default="utf-8", help="CSV encoding (default utf-8)")
    ap.add_argument("--list-sheets", action="store_true",
                    help="List sheet names and exit")
    ap.add_argument("--dtype-str", action="store_true",
                    help="Read all cells as strings (prevents pandas date parsing)")
    args = ap.parse_args()

    xlsx_path = Path(args.xlsx)
    if not xlsx_path.exists():
        raise SystemExit(f"Input file not found: {xlsx_path}")

    # List sheets if requested
    xl = pd.ExcelFile(xlsx_path)
    if args.list_sheets:
        print("Sheets:")
        for i, name in enumerate(xl.sheet_names):
            print(f"  [{i}] {name}")
        return

    # Resolve sheet param to name or index
    sheet_param = args.sheet
    try:
        # if sheet is like "0", "1", interpret as index
        sheet_param = int(sheet_param)
    except ValueError:
        # keep as string name
        pass

    # header handling
    header = args.header_row  # None = let pandas detect; int = 0-based row index for headers

    read_kwargs = {"sheet_name": sheet_param, "header": header}
    if args.dtype_str:
        read_kwargs["dtype"] = str

    df = pd.read_excel(xlsx_path, **read_kwargs)

    # Write CSV
    out_path = Path(args.csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, sep=args.sep, encoding=args.encoding)
    print(f"Saved: {out_path.resolve()}")

if __name__ == "__main__":
    main()
