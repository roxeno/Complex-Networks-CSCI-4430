import glob
import json
import os
import time
from collections import defaultdict
import networkx as nx
import owlready2 as owl
import matplotlib.pyplot as plt
import numpy as np

#winget install Microsoft.OpenJDK.17 on cmd.exe
owl.JAVA_EXE = r"C:\Program Files\Microsoft\jdk-17.0.21.21-hotspot\bin\java.exe"  # Replace with your actual java.exe path


# ==============================================================================
# 1. DATA & CENTRALITY EXTRACTION (Step 1 of Paper)
# ==============================================================================
def load_all_circles(folder_path="dataset/facebook"):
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
    m = nx.read_edgelist(edgelist_path, nodetype=int)

    if os.path.exists(cache_path):
        with open(cache_path, "r") as f:
            cached = json.load(f)
        deg = {int(k): v for k, v in cached["deg"].items()}
        btw = {int(k): v for k, v in cached["btw"].items()}
        clo = {int(k): v for k, v in cached["clo"].items()}
    else:
        print("Computing exact Degree, Betweenness, and Closeness centralities...")
        deg = nx.degree_centrality(m)
        btw = nx.betweenness_centrality(m)
        clo = nx.closeness_centrality(m)
        with open(cache_path, "w") as f:
            json.dump({"deg": deg, "btw": btw, "clo": clo}, f)

    return m, deg, btw, clo


# ==============================================================================
# 2. FULL OWL 2 DL ONTOLOGY SCHEMA (38 Classes, 19 Object Props, 17 Data Props)
# ==============================================================================
def build_full_facebook_ontology(graph, deg, btw, clo, user_to_circles, all_circle_ids, threshold=0.02):
    onto = owl.get_ontology("http://example.org/facebook_ontology.owl")

    with onto:
        # --- 38 CLASSES (Fig. 2 & Table 1) ---
        class User(owl.Thing): pass
        class Moderator(User): pass
        class ContentCreator(User): pass
        class NewUser(User): pass
        class VeteranUser(User): pass
        class RegularUser(User): pass
        class Connector(User): pass
        class Follower(User): pass
        class Spammer(User): pass
        class InfluentialUser(User): pass
        class InactiveUser(User): pass
        class Administrator(User): pass

        class Activity(owl.Thing): pass
        class Post(Activity): pass
        class Like(Activity): pass
        class Comment(Activity): pass
        class Mention(Activity): pass
        class FriendRequest(Activity): pass
        class Reaction(Activity): pass
        class Share(Activity): pass
        class Message(Activity): pass
        class Tag(Activity): pass

        class Group(owl.Thing): pass
        class InterestGroup(Group): pass
        class SubCommunity(Group): pass

        class Topic(owl.Thing): pass
        class Event(owl.Thing): pass
        class Page(owl.Thing): pass
        class Location(owl.Thing): pass
        class Interest(owl.Thing): pass
        class Expertise(owl.Thing): pass
        class Sentiment(owl.Thing): pass
        class Timestamp(owl.Thing): pass
        class EngagementRate(owl.Thing): pass
        class InfluenceScore(owl.Thing): pass
        class LoginActivity(owl.Thing): pass
        class Session(owl.Thing): pass

        # --- 19 OBJECT PROPERTIES (Fig. 3 & Table 1) ---
        class belongsToGroup(User >> Group): pass
        class commentedOn(User >> Post): pass
        class commentOn(User >> Activity): pass
        class createdPost(User >> Post): pass
        class hasFollower(User >> Follower): pass
        class follows(Follower >> User):
            inverse_property = hasFollower
        class friendOf(User >> User, owl.SymmetricProperty): pass
        class hasExpertiseIn(User >> Expertise): pass
        class hasInterest(User >> Interest): pass
        class hasRole(User >> owl.Thing): pass
        class likePost(User >> Post): pass
        class memberOf(User >> Group): pass
        class mentionedUserIn(User >> Post): pass
        class organizedEvent(User >> Event): pass
        class participatesIn(User >> Event): pass
        class reactedTo(User >> Activity): pass
        class sentMessageTo(User >> User): pass
        class shared(User >> Post): pass
        class taggedUserIn(User >> Post): pass

        class activityLevel(User >> int, owl.FunctionalProperty): pass
        class friendshipWeight(User >> float, owl.FunctionalProperty): pass
        class hasEmail(User >> str, owl.FunctionalProperty): pass
        class hasEngagementRate(User >> float, owl.FunctionalProperty): pass
        class hasEventDate(Event >> str, owl.FunctionalProperty): pass
        class hasInfluenceScore(User >> float, owl.FunctionalProperty): pass
        class hasJoinDate(User >> str, owl.FunctionalProperty): pass
        class hasLastLogin(User >> str, owl.FunctionalProperty): pass
        class hasLocationName(Location >> str, owl.FunctionalProperty): pass
        class hasMessageContent(Message >> str, owl.FunctionalProperty): pass
        class hasPostTime(Post >> str, owl.FunctionalProperty): pass
        class hasReputationScore(User >> float, owl.FunctionalProperty): pass
        class hasSentimentScore(Sentiment >> float, owl.FunctionalProperty): pass
        class hasTopic(Topic >> str, owl.FunctionalProperty): pass
        class hasUsername(User >> str, owl.FunctionalProperty): pass
        class importance(User >> float, owl.FunctionalProperty): pass
        class trustScore(User >> float, owl.FunctionalProperty): pass


        class hasHighInfluence(User >> bool, owl.FunctionalProperty): pass
        class isConnector(User >> bool, owl.FunctionalProperty): pass
        class isHighlyConnected(User >> bool, owl.FunctionalProperty): pass

    # Populate Group individuals from SNAP .circles
    group_individuals = {cid: InterestGroup(cid) for cid in all_circle_ids}

    # Populate User individuals & data properties (Fig. 5)
    user_individuals = {}
    max_deg = max(deg.values()) if deg else 1.0

    for node in graph.nodes():
        u = User(f"User_{node}")
        circles = user_to_circles.get(node, [])

        # Quantitative behavioral & topological metrics (matching Fig. 5)
        u.hasUsername = f"User_{node}"
        u.activityLevel = int(graph.degree(node))
        u.importance = float((deg[node] + btw[node] + clo[node]) / 3.0)
        u.trustScore = float(clo[node])
        u.friendshipWeight = float(1.0 + (len(circles) * 0.1))
        u.hasInfluenceScore = float(deg[node])
        u.hasEngagementRate = float(deg[node] / max_deg)
        u.hasReputationScore = float((deg[node] + clo[node]) / 2.0)

        for cid in circles:
            u.memberOf.append(group_individuals[cid])
            u.belongsToGroup.append(group_individuals[cid])

        # Semantic role assignment gated by centrality threshold + circle structure
        if deg[node] >= threshold and btw[node] >= threshold:
            u.is_a.append(InfluentialUser)
        elif btw[node] >= threshold or (len(circles) >= 2 and deg[node] >= threshold):
            u.is_a.append(Connector)
        elif graph.degree(node) <= 1 and len(circles) == 0:
            u.is_a.append(InactiveUser)
        else:
            u.is_a.append(RegularUser)

        user_individuals[node] = u

    # Assert friendOf edges
    for u_id, v_id in graph.edges():
        user_individuals[u_id].friendOf.append(user_individuals[v_id])

    return onto, user_individuals


# ==============================================================================
# 3. HERMIT REASONING, SPARQL RULES & OBPS SPLITTING (Steps 2, 3 & 4)
# ==============================================================================
def run_obps_experiment(graph, deg, btw, clo, user_to_circles, all_circle_ids, threshold=0.02, run_hermit=True):
    onto, user_individuals = build_full_facebook_ontology(
        graph, deg, btw, clo, user_to_circles, all_circle_ids, threshold=threshold
    )

    # Start execution timer for reasoning + splitting + PageRank (matching paper benchmarks)
    t_start = time.time()

    # Step 2a: Run HermiT OWL 2 DL Reasoner for consistency & class inference
    if run_hermit:
        with onto:
            owl.sync_reasoner(infer_property_values=False)

    # Step 2b: Execute the 3 SPARQL INSERT Rules (Page 7 of Paper)
    world = onto.world
    with onto:
        for (u,) in world.sparql("""
            PREFIX : <http://example.org/facebook_ontology.owl#>
            SELECT ?user WHERE { ?user a :InfluentialUser . }
        """):
            u.hasHighInfluence = True

        for (u,) in world.sparql("""
            PREFIX : <http://example.org/facebook_ontology.owl#>
            SELECT ?user WHERE { ?user a :Connector . }
        """):
            u.isConnector = True

        for (u,) in world.sparql("""
            PREFIX : <http://example.org/facebook_ontology.owl#>
            SELECT DISTINCT ?user WHERE {
                ?user a :RegularUser ;
                      :friendOf ?friend .
                ?friend a :InfluentialUser .
            }
        """):
            u.isHighlyConnected = True

    # Step 3: Algorithm 1 - Parallel Splitting (Filter G -> G') & Louvain Clustering
    important_nodes = []
    node_weights = {}

    for node, u in user_individuals.items():
        if onto.InfluentialUser in u.is_a:
            important_nodes.append(node)
            node_weights[node] = 1.0
        elif onto.Connector in u.is_a:
            important_nodes.append(node)
            node_weights[node] = 0.75

    G_prime = graph.subgraph(important_nodes).copy()
    communities = nx.community.louvain_communities(G_prime, seed=42) if G_prime.number_of_nodes() > 0 else []

    # Step 4: Algorithm 2 - Ontology-Weighted PageRank on G'
    if G_prime.number_of_nodes() > 0:
        pr_scores = nx.pagerank(G_prime)
        weighted_scores = {
            node: pr_scores[node] * node_weights.get(node, 0.5)
            for node in G_prime.nodes()
        }
        max_score = max(weighted_scores.values()) if weighted_scores else 1.0
        normalized_scores = {k: v / max_score for k, v in weighted_scores.items()}
        ranked_players = sorted(normalized_scores.items(), key=lambda x: x[1], reverse=True)
    else:
        ranked_players = []

    exec_time = time.time() - t_start
    return onto, ranked_players, communities, G_prime, user_individuals, exec_time


# ==============================================================================
# 4. GROUND TRUTH, EVALUATION & PLOTS (Section 4 of Paper)
# ==============================================================================
def get_pseudo_ground_truth(graph, deg, btw):
    top_k = max(1, int(0.05 * graph.number_of_nodes()))
    top_deg = {n for n, _ in sorted(deg.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    top_btw = {n for n, _ in sorted(btw.items(), key=lambda x: x[1], reverse=True)[:top_k]}
    return top_deg.intersection(top_btw)


def evaluate_predictions(predicted_nodes, true_nodes):
    pred_set = set(predicted_nodes)
    tp = len(pred_set.intersection(true_nodes))
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(true_nodes) if true_nodes else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1

def visualize_forest_clearing(full_graph, G_prime, communities, top_players):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: Raw Graph G (4,039 nodes)
    pos_full = nx.spring_layout(full_graph, seed=42, iterations=30)
    nx.draw_networkx_edges(full_graph, pos_full, ax=axes[0], alpha=0.05, edge_color="gray")
    nx.draw_networkx_nodes(full_graph, pos_full, ax=axes[0], node_size=12, node_color="#2b5c8f")
    axes[0].set_title(f"Before OBPS: Raw Graph G ({full_graph.number_of_nodes()} nodes)")
    axes[0].axis("off")

    # Right: Pruned Subgraph G' colored by Louvain communities
    pos_prime = nx.spring_layout(G_prime, seed=42, iterations=50)
    node_to_cluster = {
        node: idx for idx, comm in enumerate(communities) for node in comm
    }
    colors = [node_to_cluster[n] for n in G_prime.nodes()]
    sizes = [120 if n in top_players else 25 for n in G_prime.nodes()]

    nx.draw_networkx_edges(G_prime, pos_prime, ax=axes[1], alpha=0.12, edge_color="gray")
    nx.draw_networkx_nodes(
        G_prime, pos_prime, ax=axes[1],
        node_color=colors, cmap=plt.cm.tab10, node_size=sizes, alpha=0.9
    )
    axes[1].set_title(
        f"After OBPS: Filtered Graph G' ({G_prime.number_of_nodes()} nodes, {len(communities)} Clusters)"
    )
    axes[1].axis("off")

    plt.tight_layout()
    plt.savefig("obps_forest_comparison_researcher.png", dpi=300)
    plt.show()

def plot_baseline_comparison(results, save_path="obps_baseline_comparison_researcher.png"):
    methods = [row[0] for row in results]
    precision_scores = [row[3] for row in results]
    recall_scores = [row[4] for row in results]
    f1_scores = [row[5] for row in results]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))

    bars_p = ax.bar(x - width, precision_scores, width, label="Precision", color="#2b5c8f")
    bars_r = ax.bar(x, recall_scores, width, label="Recall", color="#4a90e2")
    bars_f1 = ax.bar(x + width, f1_scores, width, label="F1-Score", color="#e67e22")

    for bars in (bars_p, bars_r, bars_f1):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_ylabel("Score", fontsize=11, fontweight="bold")
    ax.set_title(
        "Key-Player Detection: Full OBPS (HermiT + SPARQL) vs. Traditional Baselines",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=10)
    ax.set_ylim(0, min(1.0, max(max(precision_scores), max(recall_scores), max(f1_scores)) + 0.15))
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    print(f"Saved grouped bar chart to {save_path}")


def run_traditional_baselines(graph, clo, true_players, obps_ranked, obps_time, obps_nodes, k=None):
    if k is None:
        k = len(true_players)

    results = []

    # 1. Traditional Closeness Centrality
    t0 = time.time()
    clo_top = [n for n, _ in sorted(clo.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate_predictions(clo_top, true_players)
    results.append(("Closeness Centrality", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 2. Traditional Eigenvector Centrality
    t0 = time.time()
    eig = nx.eigenvector_centrality(graph, max_iter=500)
    eig_top = [n for n, _ in sorted(eig.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate_predictions(eig_top, true_players)
    results.append(("Eigenvector Centrality", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 3. Traditional Full-Graph PageRank (No Ontology, No Pruning)
    t0 = time.time()
    pr = nx.pagerank(graph)
    pr_top = [n for n, _ in sorted(pr.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate_predictions(pr_top, true_players)
    results.append(("Full-Graph PageRank", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 4. Ablation: Full-Graph Louvain + PageRank (Clustering WITHOUT Ontology Pruning)
    t0 = time.time()
    full_comms = nx.community.louvain_communities(graph, seed=42)
    comm_size = {n: len(c) / graph.number_of_nodes() for c in full_comms for n in c}
    ablation_scores = {n: pr[n] * comm_size[n] for n in graph.nodes()}
    abl_top = [n for n, _ in sorted(ablation_scores.items(), key=lambda x: x[1], reverse=True)[:k]]
    p, r, f1 = evaluate_predictions(abl_top, true_players)
    results.append(("Louvain + PR (No Ontology)", graph.number_of_nodes(), time.time() - t0, p, r, f1))

    # 5. Full Researcher OBPS Pipeline (38-Class OWL + HermiT + SPARQL + Pruned Louvain + Weighted PR)
    obps_top = [n for n, _ in obps_ranked[:k]]
    p, r, f1 = evaluate_predictions(obps_top, true_players)
    results.append(("OBPS (Full OWL + HermiT)", obps_nodes, obps_time, p, r, f1))

    print("\n" + "=" * 84)
    print(f"{'Method':<32} | {'Nodes':<6} | {'Time(s)':<8} | {'Prec':<7} | {'Rec':<7} | {'F1':<7}")
    print("-" * 84)
    for name, n_count, dt, prec, rec, f1_score in results:
        print(f"{name:<32} | {n_count:<6} | {dt:<8.3f} | {prec:<7.4f} | {rec:<7.4f} | {f1_score:<7.4f}")
    print("=" * 84)

    plot_baseline_comparison(results)
    return results

def export_to_cytoscape(full_graph, G_prime, communities, ranked_players, true_players, user_individuals, onto):
    # Tag full raw graph G
    G_export = full_graph.copy()
    for n in G_export.nodes():
        G_export.nodes[n]["in_G_prime"] = n in G_prime
        G_export.nodes[n]["is_ground_truth"] = n in true_players
    nx.write_graphml(G_export, "facebook_raw_G.graphml")

    # Tag pruned subgraph G' with cluster, semantic role, score, and ground-truth labels
    node_to_cluster = {node: idx for idx, comm in enumerate(communities) for node in comm}
    score_map = dict(ranked_players)
    top_36 = {n for n, _ in ranked_players[:len(true_players)]}

    Gp_export = G_prime.copy()
    for n in Gp_export.nodes():
        u = user_individuals[n]
        role = "InfluentialUser" if onto.InfluentialUser in u.is_a else "Connector"
        Gp_export.nodes[n]["cluster_id"] = int(node_to_cluster[n])
        Gp_export.nodes[n]["semantic_role"] = role
        Gp_export.nodes[n]["obps_score"] = float(score_map.get(n, 0.0))
        Gp_export.nodes[n]["is_top_36_predicted"] = n in top_36
        Gp_export.nodes[n]["is_ground_truth"] = n in true_players

    nx.write_graphml(Gp_export, "facebook_pruned_G_prime.graphml")
    print("Exported facebook_raw_G.graphml and facebook_pruned_G_prime.graphml for Cytoscape.")
    
if __name__ == "__main__":
    m, degOfM, btwOfM, cloOfM = load_graph_and_centralities()
    user_circles, circle_ids = load_all_circles("dataset/facebook")
    true_players = get_pseudo_ground_truth(m, degOfM, btwOfM)

    print(f"Dataset: {m.number_of_nodes()} nodes, {m.number_of_edges()} edges, {len(circle_ids)} circles")
    print(f"Pseudo-Ground Truth (Top 5% Degree ∩ Betweenness): {len(true_players)} key players\n")

    best_ranked = None
    best_time = 0.0
    best_nodes = 0

    # Threshold sweep matching Figs. 8 & 9
    thresholds = [0.005, 0.01, 0.02, 0.03, 0.05]
    for thresh in thresholds:
        onto, ranked, comms, G_p, user_ind, elapsed = run_obps_experiment(
            m, degOfM, btwOfM, cloOfM, user_circles, circle_ids,
            threshold=thresh, run_hermit=True
        )

        pred_nodes = [n for n, _ in ranked[:len(true_players)]]
        prec, rec, f1 = evaluate_predictions(pred_nodes, true_players)

        print(
            f"[OBPS thresh={thresh:<5}] G' nodes: {G_p.number_of_nodes():<4} | "
            f"Clusters: {len(comms):<2} | Time: {elapsed:.3f}s | "
            f"P: {prec:.4f} | R: {rec:.4f} | F1: {f1:.4f}"
        )

        if thresh == 0.02:
            best_ranked = ranked
            best_time = elapsed
            best_nodes = G_p.number_of_nodes()
            onto.save(file="facebook_ontology_full.owl", format="rdfxml")
            print(
                f"  -> Saved facebook_ontology_full.owl | Classes: {len(list(onto.classes()))} | "
                f"ObjectProps: {len(list(onto.object_properties()))} | "
                f"DataProps: {len(list(onto.data_properties()))} | "
                f"Individuals: {len(list(onto.individuals()))}"
            )
            visualize_forest_clearing(m, G_p, comms, set(pred_nodes))
            export_to_cytoscape(m, G_p, comms, ranked, true_players, user_ind, onto)

        # Clean up ontology world so individuals do not accumulate across iterations
        onto.destroy()

    # Run traditional baselines and generate grouped comparison bar chart
    if best_ranked is not None:
        run_traditional_baselines(
            m, cloOfM, true_players, best_ranked, best_time, obps_nodes=best_nodes
        )