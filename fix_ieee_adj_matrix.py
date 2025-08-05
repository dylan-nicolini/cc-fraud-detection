import numpy as np
from scipy.sparse import lil_matrix, save_npz

edges = np.load('/home/ubuntu/antifraud/data/ieee_edges.npy')  # Update path if needed
num_nodes = 590540  # Set to match features/labels

adj = lil_matrix((num_nodes, num_nodes), dtype=np.uint8)
for src, dst in edges:
    adj[src, dst] = 1
    adj[dst, src] = 1  # undirected

save_npz('/home/ubuntu/antifraud/data/ieee_adj_matrix.npz', adj.tocsr())
print("Fixed adjacency matrix saved as ieee_adj_matrix.npz with shape:", adj.shape)
