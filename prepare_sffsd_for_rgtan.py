import pandas as pd
import os

DATA_PATH = "data/S-FFSD.csv"
NEOFULL_PATH = "data/S-FFSDneofull.csv"
NEIGH_FEAT_PATH = "data/S-FFSD_neigh_feat.csv"

print(f"Loading input dataset: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)

# Check for correct fraud label column
if 'Labels' not in df.columns:
    raise ValueError("Missing 'Labels' column in S-FFSD.csv. Add multi-class labels (0, 1, 2).")

# Convert Labels to binary label, with -1 as unlabeled (ignored in training)
df['label'] = df['Labels'].map(lambda x: -1 if x == 2 else x)

# Generate synthetic neighborhood features (optional logic placeholder)
df['neigh_feat_1'] = df['Amount'].rolling(window=3, min_periods=1).mean()
df['neigh_feat_2'] = df['Amount'].rolling(window=5, min_periods=1).std()

# Save output files
print(f"Saving node features to {NEOFULL_PATH}")
df.to_csv(NEOFULL_PATH, index=False)

print(f"Saving neighborhood features to {NEIGH_FEAT_PATH}")
df[['neigh_feat_1', 'neigh_feat_2']].to_csv(NEIGH_FEAT_PATH, index=False)

print("✅ Preprocessing complete.")
