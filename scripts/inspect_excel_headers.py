
from pathlib import Path
import pandas as pd

RAW_DIR = Path("data/raw")

files = sorted(RAW_DIR.glob("*.xlsx"))

print("Total Excel files:", len(files))

for file in files:
    print("\n" + "=" * 70)
    print("FILE:", file.name)

    try:
        excel = pd.ExcelFile(file)

        print("SHEETS:", excel.sheet_names)

        for sheet in excel.sheet_names:
            print("\nSHEET:", sheet)

            # Inspect first 10 rows without assuming a header
            preview = pd.read_excel(
                file,
                sheet_name=sheet,
                header=None,
                nrows=10
            )

            print(preview.to_string(index=False, header=False))

            # Also inspect detected column names
            headers = pd.read_excel(
                file,
                sheet_name=sheet,
                nrows=0
            )

            print("\nDETECTED HEADERS:")
            print(list(headers.columns))

    except Exception as e:
        print("ERROR:", e)
