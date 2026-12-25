
import pandas as pd
from pathlib import Path

file = Path("data/raw/January 2024- June 2025.xlsx")

if not file.exists():
    print("File not found:", file)
    raise SystemExit

excel = pd.ExcelFile(file)

print("WORKBOOK:", file.name)
print("SHEETS:", excel.sheet_names)

for sheet in excel.sheet_names:

    print("\n" + "=" * 70)
    print("SHEET:", sheet)

    df = pd.read_excel(
        file,
        sheet_name=sheet,
        header=None,
        nrows=12
    )

    print("SHAPE:", df.shape)
    print("\nFIRST 12 ROWS:")
    print(df.to_string(index=False, header=False))

