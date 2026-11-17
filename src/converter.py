import networkx as nx
import pathlib as path

G = nx.read_edgelist("dataset/facebook-combined/facebook_combined.txt", nodetype=int)
outdir = path("../cleaned/facebook/")

# (a) CSV edge list with header — best for Cytoscape import
nx.write_edgelist(G, f"{outdir}/facebook_edges.csv", delimiter=",", data=False)

# (b) GraphML — Cytoscape imports this natively, keeps node IDs as strings
nx.write_graphml(G, f"{outdir}facebook.graphml")

# (c) GEXF — also native in Cytoscape
nx.write_gexf(G, f"{outdir}facebook.gexf")

# (d) Edge list with header via pandas (adds the header Cytoscape wants)
import pandas as pd
edges = nx.to_pandas_edgelist(G)
edges.columns = ["source", "target"]
edges.to_csv(f"{outdir}/facebook_edges_with_header.csv", index=False)