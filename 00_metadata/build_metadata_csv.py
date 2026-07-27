"""
Stage 0 — Build the LAV-DF metadata table
=========================================

Converts the LAV-DF release metadata (`metadata.min.json`, one record per video)
into a flat CSV with one row per video. Every later stage of the pipeline reads
this file.

Columns produced: file, n_fakes, fake_periods, duration, original,
modify_video, modify_audio, split, video_frames, audio_channels, audio_frames.

Output: output_data.csv  (136,304 rows — the full LAV-DF corpus)

Run:
  python build_metadata_csv.py
"""

import json
import pandas as pd


def process_large_file(file_path, output_csv):
    """Read the LAV-DF metadata JSON and write it out as a flat CSV."""
    print(f"Reading file: {file_path}")
    with open(file_path, "r", encoding="utf-8") as file:
        content = file.read().strip()

    data = json.loads(content)
    df = pd.DataFrame(data)
    print(df.head())
    df.to_csv(output_csv)
    print(f"Wrote {len(df)} rows to {output_csv}")


if __name__ == "__main__":
    process_large_file("dataset/LAV-DF/metadata.min.json", "output_data.csv")
