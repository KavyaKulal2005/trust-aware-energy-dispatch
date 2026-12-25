
import pandas as pd
from pathlib import Path

files = [
    "September 2023.xlsx",
    "October 2023.xlsx",
    "November 2023.xlsx",
]

for filename in files:
    path = Path("data/raw") / filename

    print("\n" + "=" * 80)
    print("FILE:", filename)

    if not path.exists():
        print("File not found")
        continue

    excel = pd.ExcelFile(path)

    for sheet in excel.sheet_names:
        print("\nSHEET:", sheet)

        df = pd.read_excel(
            path,
            sheet_name=sheet,
            header=0,
            nrows=5
        )

        print("\nCOLUMN COUNT:", len(df.columns))

        for i, col in enumerate(df.columns):
            print(f"{i}: {repr(col)}")

        print("\nSAMPLE DATA:")
        print(df.head(3).to_string(index=False))
