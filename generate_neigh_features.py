import pandas as pd
import networkx as nx

# Load edges and features
edges = pd.read_csv('data/S-FFSD_edges.csv')
features = pd.read_csv('data/S-FFSD_features.csv').set_index('node_id')

# Build graph
G = nx.from_pandas_edgelist(edges, source='src', target='dst')

# Aggregate neighbor features
rows = []
for node in features.index:
    neighbors = list(G.neighbors(node))
    if neighbors:
        mean_feats = features.loc[neighbors].mean()
    else:
        mean_feats = pd.Series([0]*features.shape[1], index=features.columns)
    rows.append([node] + mean_feats.tolist())

# Save to CSV
out = pd.DataFrame(rows, columns=['node_id'] + [f'neigh_mean_{c}' for c in features.columns])
out.to_csv('data/S-FFSD_neigh_feat.csv', index=False)

print("✅ Saved neighborhood feature file to data/S-FFSD_neigh_feat.csv")
