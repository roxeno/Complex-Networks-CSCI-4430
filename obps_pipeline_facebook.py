import glob
import json
import os
import time
from collections import defaultdict
import matplotlib.pyplot as plt
import networkx as nx
import owlready2 as owl

#lite

# ==============================================================================
# DATA & GRAPH PREPROCESSING
# ==============================================================================
def load_all_circles(folder_path="dataset/facebook"):
    """Parses all *.circles ego files into {user_id: [unique_circle_ids]}."""
    user_to_circles = defaultdict(set)
    all_circle_ids = set()

    for filepath in glob.glob(os.path.join(folder_path, "*.circles")):
        ego_id = int(os.path.basename(filepath).split(".")[0])
        with open(filepath, "r") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                unique_circle = f"ego{ego_id}_{parts[0]}"
                all_circle_ids.add(unique_circle)

                user_to_circles[ego_id].add(unique_circle)
                for member_str in parts[1:]:
                    user_to_circles[int(member_str)].add(unique_circle)

    return {u: list(c) for u, c in user_to_circles.items()}, sorted(all_circle_ids)


def load_graph_and_centralities(
    edgelist_path="dataset/facebook-combined/facebook_combined.txt",
    cache_path="cache/fb_centralities_cache.json",
):
    """Loads Facebook edge list into NetworkX and caches structural centralities."""
    m = nx.read_edgelist(edgelist_path, nodetype=int)

    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cached = json.load(f)
        deg = {int(k): v for k, v in cached["deg"].items()}
        btw = {int(k): v for k, v in cached["btw"].items()}
        clo = {int(k): v for k, v in cached["clo"].items()}
    else:
        print("Computing centralities once (will cache to JSON)...")
        deg = nx.degree_centrality(m)
        btw = nx.betweenness_centrality(m)  # Use k=500 for quick test runs
        clo = nx.closeness_centrality(m)
        with open(cache_path, "w") as f:
            json.dump({"deg": deg, "btw": btw, "clo": clo}, f)

    return m, deg, btw, clo


# ==============================================================================
# ONTOLOGY-BASED PARALLEL SPLITTING (OBPS) PIPELINE
# ==============================================================================
def run_ontology_obps(
    graph, deg, btw, clo, user_to_circles, all_circle_ids,
    threshold=0.02, owl_path="facebook_ontology.owl"
):
    start_time = time.time()

    # Step 1: Define OWL 2 DL Schema
    onto = owl.get_ontology("http://example.org/facebook_ontology.owl")
    with onto:
        class User(owl.Thing): pass
        class Group(owl.Thing): pass
        class InfluentialUser(User): pass
        class Connector(User): pass
        class RegularUser(User): pass
        class InactiveUser(User): pass

        class friendOf(User >> User, owl.SymmetricProperty): pass
        class memberOf(User >> Group): pass

        class hasDegreeCentrality(User >> float, owl.FunctionalProperty): pass
        class hasBetweennessCentrality(User >> float, owl.FunctionalProperty): pass
        class hasClosenessCentrality(User >> float, owl.FunctionalProperty): pass
        class importance(User >> float, owl.FunctionalProperty): pass
        class activityLevel(User >> int, owl.FunctionalProperty): pass
        class circleCount(User >> int, owl.FunctionalProperty): pass

    # Step 2: Instantiate Groups, Users & Semantic Role Classifications
    group_individuals = {cid: Group(cid) for cid in all_circle_ids}
    user_individuals = {}

    for node in graph.nodes():
        u = User(f"User_{node}")
        circles = user_to_circles.get(node, [])

        u.hasDegreeCentrality = float(deg[node])
        u.hasBetweennessCentrality = float(btw[node])
        u.hasClosenessCentrality = float(clo[node])
        u.importance = float((deg[node] + btw[node]) / 2.0)
        u.activityLevel = int(graph.degree(node))
        u.circleCount = len(circles)

        for cid in circles:
            u.memberOf.append(group_individuals[cid])

        # Semantic classification combining threshold + circle bridging
        if deg[node] >= threshold and btw[node] >= threshold:
            u.is_a.append(InfluentialUser)
        elif btw[node] >= threshold or len(circles) >= 2:
            u.is_a.append(Connector)
        elif graph.degree(node) <= 1 and len(circles) == 0:
            u.is_a.append(InactiveUser)
        else:
            u.is_a.append(RegularUser)

        user_individuals[node] = u

    for u_id, v_id in graph.edges():
        user_individuals[u_id].friendOf.append(user_individuals[v_id])

    onto.save(file=owl_path, format="rdfxml")

    # Step 3: Parallel Splitting (Prune G -> G') & Louvain Clustering
    important_nodes = []
    node_weights = {}

    for node, u in user_individuals.items():
        if InfluentialUser in u.is_a:
            important_nodes.append(node)
            node_weights[node] = 1.0
        elif Connector in u.is_a:
            important_nodes.append(node)
            node_weights[node] = 0.75

    G_prime = graph.subgraph(important_nodes).copy()
    communities = nx.community.louvain_communities(G_prime, seed=42)

    # Step 4: Ontology-Weighted PageRank on G'
    pr_scores = nx.pagerank(G_prime)
    weighted_scores = {
        node: pr_scores[node] * node_weights.get(node, 0.5)
        for node in G_prime.nodes()
    }

    max_score = max(weighted_scores.values()) if weighted_scores else 1.0
    normalized_scores = {k: v / max_score for k, v in weighted_scores.items()}
    ranked_players = sorted(normalized_scores.items(), key=lambda x: x[1], reverse=True)

    elapsed = time.time() - start_time
    return ranked_players, communities, G_prime, elapsed


# ==============================================================================
# PART C: GROUND TRUTH & BENCHMARK EVALUATION
# ==============================================================================
def get_pseudo_ground_truth(graph, deg, btw):
    """Top 5% in BOTH degree and betweenness centrality = true key players."""
    top_k = max(1, int(0.05 * graph.number_of_nodes()))
    top_deg = {n for n, _ in sorted(deg.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    top_btw = {n for n, _ in sorted(btw.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    return top_deg.intersection(top_btw)


def evaluate(predicted_nodes, true_nodes):
    pred_set = set(predicted_nodes)
    tp = len(pred_set.intersection(true_nodes))
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(true_nodes) if true_nodes else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

# ==============================================================================
# PART D: Visualizer
# ==============================================================================

def visualize_forest_clearing(full_graph, G_prime, communities, top_36_players):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # --- LEFT: Figure 6 (The Raw Dense Forest: 4,039 nodes) ---
    pos_full = nx.spring_layout(full_graph, seed=42, iterations=30)
    nx.draw_networkx_edges(full_graph, pos_full, ax=axes[0], alpha=0.05, edge_color="gray")
    nx.draw_networkx_nodes(full_graph, pos_full, ax=axes[0], node_size=12, node_color="#2b5c8f")
    axes[0].set_title(f"Before OBPS: Raw Graph G ({full_graph.number_of_nodes()} nodes)\nTangled hairball — hard to see structure")
    axes[0].axis("off")

    # --- RIGHT: Figure 7 (Cleared Forest G': 767 nodes in 10 Louvain Clusters) ---
    pos_prime = nx.spring_layout(G_prime, seed=42, iterations=50)

    # Color each node by which of the 10 Louvain clusters it belongs to
    node_to_cluster = {}
    for cluster_idx, comm in enumerate(communities):
        for node in comm:
            node_to_cluster[node] = cluster_idx

    colors = [node_to_cluster[n] for n in G_prime.nodes()]
    # Make the top 36 predicted key players larger so they stand out
    sizes = [120 if n in top_36_players else 25 for n in G_prime.nodes()]

    nx.draw_networkx_edges(G_prime, pos_prime, ax=axes[1], alpha=0.12, edge_color="gray")
    nx.draw_networkx_nodes(
        G_prime, pos_prime, ax=axes[1],
        node_color=colors, cmap=plt.cm.tab10, node_size=sizes, alpha=0.9
    )
    axes[1].set_title(
        f"After OBPS: Filtered Graph G' ({G_prime.number_of_nodes()} nodes)\n"
        f"{len(communities)} Louvain Clusters (Large dots = Top 36 Key Players)"
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("obps_forest_comparison.png", dpi=300)
    plt.show()

def run_traditional_baselines(graph, clo, true_players, obps_ranked, obps_time, obps_nodes, k=None):
    if k is None:
        k = len(true_players)

    results = []

    # 1. Traditional Closeness Centrality
    t0 = time.time()
    clo_top = [n for n, _ in sorted(clo.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate(clo_top, true_players)
    results.append(("Closeness Centrality", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 2. Traditional Eigenvector Centrality
    t0 = time.time()
    eig = nx.eigenvector_centrality(graph, max_iter=500)
    eig_top = [n for n, _ in sorted(eig.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate(eig_top, true_players)
    results.append(("Eigenvector Centrality", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 3. Traditional Full-Graph PageRank (No Ontology, No Pruning)
    t0 = time.time()
    pr = nx.pagerank(graph)
    pr_top = [n for n, _ in sorted(pr.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate(pr_top, true_players)
    results.append(("Full-Graph PageRank", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 4. Ablation: Full-Graph Louvain + PageRank (Clustering WITHOUT Ontology Pruning)
    t0 = time.time()
    full_comms = nx.community.louvain_communities(graph, seed=42)
    comm_size = {n: len(c) / graph.number_of_nodes() for c in full_comms for n in c}
    ablation_scores = {n: pr[n] * comm_size[n] for n in graph.nodes()}
    abl_top = [n for n, _ in sorted(ablation_scores.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate(abl_top, true_players)
    results.append(("Louvain + PR (No Ontology)", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 5. Your OBPS Method (at optimal threshold = 0.02)
    obps_top = [n for n, _ in obps_ranked[:k]]
    p, r, f1 = evaluate(obps_top, true_players)
    results.append(("OBPS (Lite Ontology Pipeline)", obps_nodes, obps_time, p, r, f1))

    print("\n" + "=" * 84)
    print(f"{'Method':<32} | {'Nodes':<6} | {'Time(s)':<8} | {'Prec':<7} | {'Rec':<7} | {'F1':<7}")
    print("-" * 84)
    for name, n_count, dt, prec, rec, f1_score in results:
        print(f"{name:<32} | {n_count:<6} | {dt:<8.3f} | {prec:<7.4f} | {rec:<7.4f} | {f1_score:<7.4f}")
    print("=" * 84)
    return results


if __name__ == "__main__":
    m, degOfM, btwOfM, cloOfM = load_graph_and_centralities()
    user_circles, circle_ids = load_all_circles("dataset/facebook")
    true_players = get_pseudo_ground_truth(m, degOfM, btwOfM)

    print(f"Loaded {m.number_of_nodes()} nodes, {m.number_of_edges()} edges, {len(circle_ids)} circles.")
    print(f"Pseudo-ground truth key players (top 5% overlap): {len(true_players)} nodes\n")

    best_ranked = None
    best_time = 0.0
    best_nodes = 0
    best_comms = None
    best_G_p = None
    best_top_pred = None

    for thresh in [0.005, 0.01, 0.02, 0.03, 0.05]:
        ranked, comms, G_p, obps_time = run_ontology_obps(
            m, degOfM, btwOfM, cloOfM, user_circles, circle_ids, threshold=thresh
        )
        top_pred = [n for n, _ in ranked[:len(true_players)]]
        prec, rec, f1 = evaluate(top_pred, true_players)
        print(
            f"[OBPS thresh={thresh:<5}] G' nodes: {G_p.number_of_nodes():<4} | "
            f"Clusters: {len(comms):<2} | Time: {obps_time:.3f}s | "
            f"P: {prec:.4f} | R: {rec:.4f} | F1: {f1:.4f}"
        )

        if thresh == 0.02:
            best_ranked = ranked
            best_time = obps_time
            best_nodes = G_p.number_of_nodes()
            best_comms = comms
            best_G_p = G_p
            best_top_pred = top_pred

    # Compare optimal OBPS (thresh=0.02) against all 4 traditional baselines
    if best_ranked is not None:
        run_traditional_baselines(
            m, cloOfM, true_players, best_ranked, best_time, obps_nodes=best_nodes
        )
        visualize_forest_clearing(m, best_G_p, best_comms, set(best_top_pred))