import json
import os
import time
import networkx as nx
import owlready2 as owl

# Connect Facebook dataset to NetworkX
# m = meta = facebook
m = nx.read_edgelist("dataset/facebook-combined/facebook_combined.txt", nodetype=int)

# Compute & cache centralities (prevents waiting minutes on every run)
CACHE_FILE = "fb_centralities_cache.json"

if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r") as f:
        cached = json.load(f)
    degOfM = {int(k): v for k, v in cached["deg"].items()}
    btwOfM = {int(k): v for k, v in cached["btw"].items()}
    cloOfM = {int(k): v for k, v in cached["clo"].items()}
else:
    print("Computing centralities (will be cached for future runs)...")
    degOfM = nx.degree_centrality(m)
    btwOfM = nx.betweenness_centrality(m)  # Pass k=500 for fast testing
    cloOfM = nx.closeness_centrality(m)
    with open(CACHE_FILE, "w") as f:
        json.dump({"deg": degOfM, "btw": btwOfM, "clo": cloOfM}, f)


def get_pseudo_ground_truth(graph, deg, btw):
    """Top 5% in BOTH degree and betweenness centrality = true key players (label 1)."""
    n = graph.number_of_nodes()
    top_k = max(1, int(0.05 * n))

    top_deg = {node for node, _ in sorted(deg.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    top_btw = {node for node, _ in sorted(btw.items(), key=lambda x: x[1], reverse=True)[:top_k]}

    return top_deg.intersection(top_btw)


def run_ontology_obps(graph, deg, btw, clo, threshold=0.02, owl_path="facebook_ontology.owl"):
    start_time = time.time()

    # --- Build OWL 2 DL Ontology Schema ---
    onto = owl.get_ontology("http://example.org/facebook_ontology.owl")

    with onto:
        # Core & User Role Classes
        class User(owl.Thing): pass
        class Group(owl.Thing): pass
        class InfluentialUser(User): pass
        class Connector(User): pass
        class RegularUser(User): pass
        class InactiveUser(User): pass

        # Object Properties (Relationships)
        class friendOf(User >> User, owl.SymmetricProperty): pass
        class memberOf(User >> Group): pass

        # Data Properties (Structural & Semantic Attributes)
        class hasDegreeCentrality(User >> float, owl.FunctionalProperty): pass
        class hasBetweennessCentrality(User >> float, owl.FunctionalProperty): pass
        class hasClosenessCentrality(User >> float, owl.FunctionalProperty): pass
        class importance(User >> float, owl.FunctionalProperty): pass
        class activityLevel(User >> int, owl.FunctionalProperty): pass

    # --- Populate Individuals & Enrich with Metrics ---
    user_individuals = {}
    for node in graph.nodes():
        u = User(f"User_{node}")
        u.hasDegreeCentrality = float(deg[node])
        u.hasBetweennessCentrality = float(btw[node])
        u.hasClosenessCentrality = float(clo[node])
        u.importance = float((deg[node] + btw[node]) / 2.0)
        u.activityLevel = int(graph.degree(node))
        user_individuals[node] = u

        # Role classification rules at threshold (default 0.02)
        if deg[node] >= threshold and btw[node] >= threshold:
            u.is_a.append(InfluentialUser)
        elif btw[node] >= threshold:
            u.is_a.append(Connector)
        elif graph.degree(node) <= 1:
            u.is_a.append(InactiveUser)
        else:
            u.is_a.append(RegularUser)

    # Add friendship edges as object properties
    for u_id, v_id in graph.edges():
        user_individuals[u_id].friendOf.append(user_individuals[v_id])

    # Save OWL file (inspectable in Protégé)
    onto.save(file=owl_path, format="rdfxml")

    # --- Parallel Splitting (Prune Graph G -> G') ---
    important_nodes = []
    node_weights = {}

    for node, u in user_individuals.items():
        if InfluentialUser in u.is_a:
            important_nodes.append(node)
            node_weights[node] = 1.0
        elif Connector in u.is_a:
            important_nodes.append(node)
            node_weights[node] = 0.75

    # Construct reduced graph G' containing only InfluentialUser & Connector nodes
    G_prime = graph.subgraph(important_nodes).copy()

    # Louvain community detection on G'
    communities = nx.community.louvain_communities(G_prime, seed=42)

    # --- Ontology-Weighted PageRank on G' ---
    pr_scores = nx.pagerank(G_prime)
    weighted_scores = {
        node: pr_scores[node] * node_weights.get(node, 0.5)
        for node in G_prime.nodes()
    }

    # Normalize scores to [0, 1] and rank top key players
    max_score = max(weighted_scores.values()) if weighted_scores else 1.0
    normalized_scores = {k: v / max_score for k, v in weighted_scores.items()}
    ranked_players = sorted(normalized_scores.items(), key=lambda x: x[1], reverse=True)

    elapsed = time.time() - start_time
    return ranked_players, communities, G_prime, elapsed


def evaluate_predictions(predicted_nodes, true_nodes):
    pred_set = set(predicted_nodes)
    tp = len(pred_set.intersection(true_nodes))
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(true_nodes) if true_nodes else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


if __name__ == "__main__":
    true_key_players = get_pseudo_ground_truth(m, degOfM, btwOfM)

    ranked_players, communities, G_prime, exec_time = run_ontology_obps(
        m, degOfM, btwOfM, cloOfM, threshold=0.02
    )

    # Select top-N predicted players matching ground-truth count (or top-K cutoff)
    top_predicted = [node for node, _ in ranked_players[:len(true_key_players)]]
    precision, recall, f1 = evaluate_predictions(top_predicted, true_key_players)

    print(f"Full Graph G: {m.number_of_nodes()} nodes, {m.number_of_edges()} edges")
    print(f"Reduced Graph G': {G_prime.number_of_nodes()} nodes, {G_prime.number_of_edges()} edges")
    print(f"Louvain Communities Detected: {len(communities)}")
    print(f"OBPS Execution Time: {exec_time:.3f}s")
    print(f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1-Score: {f1:.4f}")
    print("Top 10 Key Players:", ranked_players[:10])