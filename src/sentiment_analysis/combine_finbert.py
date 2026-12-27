import glob
import os
import pandas as pd

files = sorted(glob.glob("finbert_parts/part_*.csv"))
output = "five_companies_tweets_finbert.csv"
temp = output + ".tmp"

if   len(files) != 201:
      raise RuntimeError(f"Expected 201 chunks; found {len(files)}")

total    = 0

try:
      if os.path.exists(temp):
          os.remove(temp)

      for i, file in enumerate(files):
          df = pd.read_csv(file)

          if i == 0:
              if "finbert_label" not in df.columns:
                  raise ValueError("FinBERT labels missing")
          elif list(df.columns) != columns:
              raise ValueError(f"Column mismatch in {file}")

          columns = df.columns.tolist()
          df.to_csv(temp, mode="w" if i == 0 else "a",
                    header=(i == 0), index=False)

          total += len(df)
          print(f"[{i+1}/201] Total rows: {total:,}")

      if total != 4_008_876:
          raise ValueError(f"Expected 4,008,876 rows; got {total:,}")

      os.replace(temp, output)
      print("\nSUCCESS!")
      print(f"File: {output}")
      print(f"Rows: {total:,}")

except   Exception:
      print(f"Stopped. Check error above. Temporary file: {temp}")
      raise
