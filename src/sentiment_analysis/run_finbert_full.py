import os
import glob
import time
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ---------------- SETTINGS ----------------
INPUT_FILE = "five_companies_tweets.csv"
OUTPUT_DIR = "finbert_parts"
CHUNK_SIZE = 20000
BATCH_SIZE = 32
MAX_LENGTH = 128
MODEL_NAME = "ProsusAI/finbert"
# ------------------------------------------

os.makedirs(OUTPUT_DIR,   exist_ok=True)

if   not os.path.exists(INPUT_FILE):
      raise FileNotFoundError(
          f"Cannot find {INPUT_FILE}. Run this script from the folder containing it."
      )

device   = torch.device(
      "mps" if torch.backends.mps.is_available()
      else "cuda" if torch.cuda.is_available()
      else "cpu"
)

print(f"Using    device: {device}")
print("Loading    FinBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

# Read FinBERT's actual label names rather than assuming label order.
id2label = model.config.id2label
label_names = {
    int(i): str(label).lower().strip()
    for i, label in id2label.items()
}
print("Model labels:", label_names)

def   predict_texts(texts):
      """Predict sentiment in batches; return labels, confidence, and probabilities."""
      results = []

      for start in range(0, len(texts), BATCH_SIZE):
          batch_texts = texts[start:start + BATCH_SIZE]

          tokens = tokenizer(
               batch_texts,
               padding=True,
               truncation=True,
               max_length=MAX_LENGTH,
               return_tensors="pt"
          )
          tokens = {k: v.to(device) for k, v in tokens.items()}

          with torch.inference_mode():
              logits = model(**tokens).logits
              probabilities = torch.softmax(logits, dim=1)

          probabilities = probabilities.cpu()
          scores, predictions = probabilities.max(dim=1)

          for row_idx, pred_idx in enumerate(predictions.tolist()):
              pred_label = label_names[pred_idx]
              results.append({
                  "finbert_label": pred_label,
                  "finbert_confidence": float(scores[row_idx]),
                  "finbert_positive": float(
                      probabilities[row_idx, next(
                          i for i, name in label_names.items()
                          if "positive" in name
                      )]
                  ),
                  "finbert_negative": float(
                      probabilities[row_idx, next(
                          i for i, name in label_names.items()
                          if "negative" in name
                      )]
                  ),
                  "finbert_neutral": float(
                      probabilities[row_idx, next(
                          i for i, name in label_names.items()
                          if "neutral" in name
                      )]
                  ),
              })

      return results

start_time     = time.time()
total_processed     = 0

# Each chunk gets its own file. If the script is restarted, completed
# chunks are skipped instead of being processed again.
reader = pd.read_csv(INPUT_FILE, chunksize=CHUNK_SIZE)

for   chunk_number, chunk in enumerate(reader):
      part_file = os.path.join(
          OUTPUT_DIR, f"part_{chunk_number:05d}.csv"
      )

      if os.path.exists(part_file):
          print(f"Skipping completed chunk {chunk_number}: {part_file}")
          continue

      if "body" not in chunk.columns:
          raise ValueError(
              f"'body' column not found. Available columns: {chunk.columns.tolist()}"
          )

      print(
          f"\nProcessing chunk {chunk_number} "
          f"({len(chunk):,} rows)..."
      )

      # Process each distinct text only once within this chunk.
      # This also avoids sending empty tweet bodies to FinBERT.
      texts = chunk["body"].fillna("").astype(str)
      unique_texts = texts.unique().tolist()
      nonempty_texts = [t for t in unique_texts if t.strip()]

      print(
          f"Unique texts: {len(unique_texts):,}; "
          f"non-empty texts: {len(nonempty_texts):,}"
      )

      predictions_by_text = {}
      predictions = predict_texts(nonempty_texts)

      for text, prediction in zip(nonempty_texts, predictions):
          predictions_by_text[text] = prediction

      # Empty tweets receive an explicit marker rather than fake sentiment.
      output_rows = []
      for text in texts:
          if not text.strip():
              output_rows.append({
                  "finbert_label": "empty",
                  "finbert_confidence": None,
                  "finbert_positive": None,
                  "finbert_negative": None,
                  "finbert_neutral": None,
              })
          else:
              output_rows.append(predictions_by_text[text])

      output_chunk = chunk.copy()
      prediction_frame = pd.DataFrame(output_rows, index=chunk.index)
      for column in prediction_frame.columns:
          output_chunk[column] = prediction_frame[column].values

      # Write to a temporary file first; rename only after a successful save.
      temp_file = part_file + ".tmp"
      output_chunk.to_csv(temp_file, index=False)
      os.replace(temp_file, part_file)

      total_processed += len(chunk)
      elapsed = (time.time() - start_time) / 60
      print(
          f"Saved {part_file} | {len(chunk):,} rows | "
          f"elapsed this run: {elapsed:.1f} min"
      )

print("\nAll chunks processed or already completed.")
print(f"Time this run: {(time.time() - start_time) / 60:.1f} minutes")
print(f"Chunk files are saved in: {OUTPUT_DIR}/")
print("Next: combine the chunk files into one final CSV.")
