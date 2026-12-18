"""
    G2TA: graph -> table transformation 
    based on structural and attribute features extraction from the graph
"""
import pickle
import random
import pandas as pd
import numpy as np
import networkx as nx
from scipy import sparse
from networkx.algorithms.community import greedy_modularity_communities  # girvan_newman,
from collections import Counter  # defaultdict,
from tqdm import tqdm
from math import log2
from sklearn.preprocessing import normalize  # , OneHotEncoder

# Parameters
WALK_LEN = 3
N_GRAM = 3
BASE_WALKS = 3
WALK_SCALE = 0.5
MAX_WALKS = 20
SIM_THRESHOLD = 0.9  # for cosine similarity of attributes


def random_walk(G, start_node, walk_len, is_directed=False):
    walk = [start_node]
    current = start_node
    for _ in range(walk_len - 1):
        neighbors = list(G.neighbors(current))
        walk_not_cand = set(walk)
        if not is_directed:  # if not directed we don't want to allow the walk to have the same node, but to let it explore
            neighbors_cand = [x for x in neighbors if x not in walk_not_cand]
            if not neighbors_cand:
                break
        else:
            neighbors_cand = neighbors
        if not neighbors_cand:
            break
        current = random.choice(neighbors_cand)
        walk.append(current)
    return walk


def walk_to_degree_ngrams(G, walk, n=N_GRAM):
    deg_seq = [G.degree(node) for node in walk]
    return [tuple(deg_seq[i:i + n]) for i in range(len(deg_seq) - n + 1)]


def extract_degree_ngram_sets(G, is_directed=False):
    node_to_ngrams = {}
    for node in tqdm(G.nodes(), desc="Extracting n-gram sets"):
        degree = G.degree(node)
        num_walks = min(MAX_WALKS, int(BASE_WALKS + WALK_SCALE * degree))
        ngram_set = set()
        for _ in range(num_walks):
            walk = random_walk(G, node, WALK_LEN, is_directed)
            ngram_set.update(walk_to_degree_ngrams(G, walk, N_GRAM))
        node_to_ngrams[node] = ngram_set
    return node_to_ngrams


def jaccard_dist(set1, set2):
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return 1 - intersection / union if union > 0 else 1


def approx_edit_distance(set1, set2):
    jd = jaccard_dist(set1, set2)
    len1, len2 = len(set1), len(set2)
    alpha = min(len1, len2) / max(len1, len2) if max(len1, len2) > 0 else 0
    return (1 + alpha * (jd - 1)) / (
            2 - jd) if jd < 2 else 1  # jd is the Jaccard distance (in [0,1] usually) but for saftey


def compute_ngram_structure_score(G, node_to_ngrams):
    structure_scores = {}
    for node in tqdm(G.nodes(), desc="Computing structure scores"):
        neighbors = list(G.neighbors(node))
        scores = []
        for nbr in neighbors:
            score = approx_edit_distance(node_to_ngrams[node], node_to_ngrams[nbr])
            scores.append(score)
        structure_scores[node] = (1 - np.mean(scores)) if scores else 2
    return structure_scores


def compute_nk_features(G):
    # nK series - based on the paper of blind deanonymization attack
    nk0, nk1, nk2, same_bin_1hop, same_bin_2hop = {}, {}, {}, {}, {}
    for node in tqdm(G.nodes(), desc="Computing nK features"):
        my_deg = G.degree(node)
        hop1_degs = [G.degree(nbr) for nbr in G.neighbors(node)]
        nk0[node] = my_deg
        nk1[node] = Counter(hop1_degs)
        same_bin_1hop[node] = hop1_degs.count(my_deg)

        second_hop = set()
        for nbr in G.neighbors(node):
            second_hop.update(G.neighbors(nbr))
        second_hop -= set(G.neighbors(node)) | {node}
        hop2_degs = [G.degree(nbr) for nbr in second_hop]
        nk2[node] = Counter(hop2_degs)
        same_bin_2hop[node] = hop2_degs.count(my_deg)

    return nk0, nk1, nk2, same_bin_1hop, same_bin_2hop


def diversity_score_blind(G, nk0, nk1, nk2):
    # based on the paper of blind de-anonymization attack = richness of the structural characteristics
# (based node, 1hop, 2hop)
# higher score = more distinguishable based on hops (and not n-grams)  needs to be in the range of [0,1]
    all_bins = sorted({d for hist in nk1.values() for d in hist})
    DS_scores = {}
    for node in tqdm(G.nodes(), desc="Computing diversity score from the nK features"):
        # v(a) = [nK0, nK1…, nK2…] ^ T
        v_a = np.concatenate([
                np.array([nk0[node]]),
                np.array([nk1[node].get(d, 0) for d in all_bins]),
                np.array([nk2[node].get(d, 0) for d in all_bins])
            ], axis=0)
        v_a_n = v_a / np.linalg.norm(v_a)
        dim_van = len(v_a_n)
        up = np.sum(v_a_n * np.log(v_a_n, where=v_a_n > 0))
        DS_scores[node] = up / np.log(dim_van)
    return DS_scores


def ngram_entropy(ngrams):
    if not ngrams:
        return 0
    freq = Counter(ngrams)
    total = len(ngrams)
    return -sum((f / total) * log2(f / total) for f in freq.values())


def compute_ngram_entropy_per_node(node_to_ngrams):
    return {node: ngram_entropy(list(ngrams)) for node, ngrams in node_to_ngrams.items()}


def compute_role_similarity_scores(G, node_to_ngrams):
    role_1hop, role_2hop, role_combined = {}, {}, {}
    for node in tqdm(G.nodes(), desc="Role similarity scores"):
        hop1 = set(G.neighbors(node))
        hop2 = set(n for h in hop1 for n in G.neighbors(h)) - hop1 - {node}

        sims_1 = [1 - approx_edit_distance(node_to_ngrams[node], node_to_ngrams[n]) for n in hop1 if
                  n in node_to_ngrams]
        sims_2 = [1 - approx_edit_distance(node_to_ngrams[node], node_to_ngrams[n]) for n in hop2 if
                  n in node_to_ngrams]

        role_1hop[node] = np.mean(sims_1) if sims_1 else 0
        role_2hop[node] = np.mean(sims_2) if sims_2 else 0
        role_combined[node] = np.mean(sims_1 + sims_2) if sims_1 or sims_2 else 0

    return role_1hop, role_2hop, role_combined


# def compute_attribute_similarity_scores(G, attr_matrix):
#     encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
#     attr_encoded = encoder.fit_transform(attr_matrix)
#     attr_encoded = normalize(attr_encoded)
#
#     mean_sim, num_sim = {}, {}
#     for i in tqdm(range(attr_encoded.shape[0]), desc="Attribute cosine features"):
#         neighbors = list(G.neighbors(i))
#         if not neighbors:
#             mean_sim[i], num_sim[i] = 0, 0
#             continue
#         sims = cosine_similarity(attr_encoded[i:i+1], attr_encoded[neighbors]).flatten()
#         mean_sim[i] = np.mean(sims)
#         num_sim[i] = np.sum(sims > SIM_THRESHOLD)
#     return mean_sim, num_sim

def compute_attribute_similarity_scores(G, attr_matrix, sim_threshold=SIM_THRESHOLD):
    # if its sparse, normalization will keep it sparse.
    attr_encoded = normalize(attr_matrix, axis=1, copy=True) 

    mean_sim1, num_sim1 = {}, {}
    mean_sim_2, num_sim_2 = {}, {}

    # Now, each row of attr_encoded is unit-length, dot=cosine
    for node in tqdm(range(attr_encoded.shape[0]),
                     desc="Attribute cosine features"):
        # 1-hop:
        neigh = list(G.neighbors(node))
        if neigh:
            # sparse row × sparse submatrix.T -> dense vector (len(neigh),)
            sims = attr_encoded[node].dot(attr_encoded[neigh].T).toarray().ravel()
            mean_sim1[node] = float(sims.mean())
            num_sim1[node] = int((sims > sim_threshold).sum())
        if not neigh:
            mean_sim1[node] = 0.0
            num_sim1[node] = 0

        # 2-hop:
        neigh2 = {nbr2 for nbr in neigh for nbr2 in G.neighbors(nbr)}
        neigh2.difference_update(neigh)
        neigh2.discard(node)
        neigh2 = list(neigh2)

        if neigh2:
            # sparse row × sparse submatrix.T -> dense vector (len(neigh),)
            sims2 = attr_encoded[node].dot(attr_encoded[neigh2].T).toarray().ravel()
            mean_sim_2[node] = float(sims2.mean())
            num_sim_2[node] = int((sims2 > sim_threshold).sum())
        if not neigh2: 
            mean_sim_2[node] = 0.0
            num_sim_2[node] = 0

    return mean_sim1, num_sim1, mean_sim_2, num_sim_2


def compute_structural_neighbor_similarity(G, node_to_ngrams):
    sim_count = {}
    for node in tqdm(G.nodes(), desc="Counting structurally similar neighbors"):
        hop1 = set(G.neighbors(node))
        hop2 = set(n for h in hop1 for n in G.neighbors(h)) - hop1 - {node}
        all_neighbors = hop1 | hop2
        count = 0
        for nbr in all_neighbors:
            sim = 1 - approx_edit_distance(node_to_ngrams[node], node_to_ngrams[nbr])
            if sim > SIM_THRESHOLD:
                count += 1
        sim_count[node] = count
    return sim_count


def compute_z_scores(feature_dict):
    values = np.array(list(feature_dict.values()))
    mean = np.mean(values)
    std = np.std(values) if np.std(values) != 0 else 1
    return {k: (v - mean) / std for k, v in feature_dict.items()}


def approx_betweeness_closeness(G, k_betw=200, k_clos=100, seed=42):
    # approximate betweenness
    betweenness = nx.betweenness_centrality(G,
                                            k=min(k_betw, G.number_of_nodes()),
                                            seed=seed,
                                            normalized=True)

    # approximate closeness by the base nodes we pick- i.e. randomly choosing nodes and from them to compute distance
    nodes = list(G.nodes())
    random.seed(seed)
    landmarks = random.sample(nodes, min(k_clos, len(nodes)))
    dist_sums = {v: 0 for v in nodes}
    for L in landmarks:
        # BFS for unweighted or Dijkstra for weighted graphs
        lengths = nx.single_source_shortest_path_length(G, L)
        for v, d in lengths.items():
            dist_sums[v] += d
    # invert (if higher- than its more central)
    closeness = {
        v: (len(landmarks) / dist_sums[v]) if dist_sums[v] > 0 else 0.0
        for v in nodes
    }
    return betweenness, closeness


def add_comm_feature(df_struct, G, is_directed):
    comms = greedy_modularity_communities(G if not is_directed else G.to_undirected())
    community_map = {
        v: cid
        for cid, comm in enumerate(comms)
        for v in comm
    }
    df_struct['community'] = (
        df_struct['node']
        .map(community_map)
        .fillna(-1)  # nodes not in the dict -> missing entries
        .astype(int)
    )
    #     comp_gen = greedy_modularity_communities(G if not is_directed else G.to_undirected())
    #     top2 = next(comp_gen)
    #     community_map = {n: i for i, comm in enumerate(top2) for n in comm}  # it will be done for all nodes
    #     df_struct['community'] = df_struct['node'].map(community_map)
    #     # but only the nodes in the df will get value- the ones that are not isolated
    # except Exception:
    #     df_struct['community'] = -1

    return df_struct


# for the features: 'hop1_deg_mean', 'hop1_deg_std', 'hop1_clust_mean', 'hop1_clust_std',
#                   'hop2_deg_mean', 'hop2_deg_std', 'hop2_clust_mean', 'hop2_clust_std'
def compute_hop_features_fast(G, degs_all_nodes, clusts_all_nodes):
    hop1_deg_mean, hop1_deg_std, hop1_clust_mean, hop1_clust_std = {}, {}, {}, {}
    hop2_deg_mean, hop2_deg_std, hop2_clust_mean, hop2_clust_std = {}, {}, {}, {}

    for node in tqdm(G.nodes(), desc="hops degree clust features"):
        # hop 1:
        hop1 = set(G.neighbors(node))
        [G.degree(nbr) for nbr in G.neighbors(node)]

        degs = [degs_all_nodes[n] for n in hop1]
        clusts = [clusts_all_nodes[n] for n in hop1]
        if degs:
            hop1_deg_mean[node] = np.mean(degs)
            # hop1_deg_std[node] = np.std(degs)
            hop1_clust_mean[node] = np.mean(clusts)
            # hop1_clust_std[node] = np.std(clusts)
        else:
            hop1_deg_mean[node] = 0
            # hop1_deg_std[node] = 0
            hop1_clust_mean[node] = 0
            # hop1_clust_std[node] = 0

        # hop 2:
        hop2 = set(n for h in hop1 for n in G.neighbors(h)) - hop1 - {node}

        degs = [G.degree(n) for n in hop2]
        clusts = [nx.clustering(G, n) for n in hop2]
        if degs:
            hop2_deg_mean[node] = np.mean(degs)
            # hop2_deg_std[node] = np.std(degs)
            hop2_clust_mean[node] = np.mean(clusts)
            # hop2_clust_std[node] = np.std(clusts)
        else:
            hop2_deg_mean[node] = 0
            # hop2_deg_std[node] = 0
            hop2_clust_mean[node] = 0
            # hop2_clust_std[node] = 0

    return hop1_deg_mean, hop1_clust_mean, hop2_deg_mean,hop2_clust_mean
        # (hop1_deg_mean, hop1_deg_std, hop1_clust_mean, hop1_clust_std, hop2_deg_mean,
            # hop2_deg_std, hop2_clust_mean, hop2_clust_std)


# main function to convert the graph to tabular format:
def generate_all_structural_features(G, attr_matrix, with_attr=1, attr_col_names=None):  
    """main function to create the table (df) from the input graph"""
    # with_attr=0 no attr, 1=attr AND no attr versions
    is_directed = G.is_directed()
    print(f"Graph is treated as {'directed' if is_directed else 'undirected'}.")
    features = {}
    isolated_nodes = list(nx.isolates(G))

    pagerank = nx.pagerank(G)
    print('after pagerank')

    G_kcore = G.copy()
    G_kcore.remove_edges_from(nx.selfloop_edges(G_kcore))
    kcore = nx.core_number(G_kcore)
    try:
        eigen = nx.eigenvector_centrality_numpy(G)
    except Exception:  # for cases of no convergence on some disconnected graphs
        try:
            eigen = nx.eigenvector_centrality(G, max_iter=10000)
        except Exception:
            eigen = {n: 0.0 for n in G.nodes()}
    print('after kcore and eigen')

    # if is_directed:
    #     print("if directed")
    #     clustering = nx.clustering(G.to_undirected())
    #     in_degree = dict(G.in_degree())
    #     out_degree = dict(G.out_degree())

    #     node_to_ngrams = extract_degree_ngram_sets(G)
    #     nk0, nk1, nk2, same1, same2 = compute_nk_features(G)
    #     ds_scores = diversity_score_blind(G, nk0, nk1, nk2)
    #     entropy_scores = compute_ngram_entropy_per_node(node_to_ngrams)
    #     role_1, role_2, role_comb = compute_role_similarity_scores(G, node_to_ngrams)
    #     num_sim_struct = compute_structural_neighbor_similarity(G, node_to_ngrams)

    #     role_comb_z = compute_z_scores(role_comb)

    #     if with_attr == 0:  # return version with no attributes
    #         for node in G.nodes():
    #             if node not in isolated_nodes:
    #                 features[node] = {
    #                     'in_degree': in_degree[node],
    #                     'out_degree': out_degree[node],
    #                     'clustering': clustering[node],
    #                     'pagerank': pagerank[node],
    #                     # 'betweenness': betweenness[node],
    #                     # 'closeness': closeness[node],

    #                     # "nK0": nk0.get(node, 0),
    #                     # "nK1": dict(nk1.get(node, {})),
    #                     # "nK2": dict(nk2.get(node, {})),
    #                     "DS_score": ds_scores.get(node, 0),
    #                     "same_degree_bin_1hop": same1.get(node, 0),
    #                     "same_degree_bin_2hop": same2.get(node, 0),
    #                     "ngram_entropy": entropy_scores.get(node, 0),
    #                     "role_similarity_1hop": role_1.get(node, 0),
    #                     "role_similarity_2hop": role_2.get(node, 0),
    #                     "role_similarity_combined": role_comb.get(node, 0),
    #                     "role_combined_zscore": role_comb_z.get(node, 0),
    #                     "num_structurally_similar_neighbors": num_sim_struct.get(node, 0)
    #                 }

    #         df_struct_no_attr = pd.DataFrame.from_dict(features, orient='index')
    #         df_struct_no_attr.index.name = 'node'
    #         df_struct_no_attr.reset_index(inplace=True)  # now you have both an index and a 'node' column
    #         df_struct_no_attr = add_comm_feature(df_struct_no_attr, G, is_directed)

    #         # only for the nodes that are in the df (meaning reachable)
    #         # df_struct_no_attr[['hop1_deg_mean', 'hop1_deg_std', 'hop1_clust_mean', 'hop1_clust_std',
    #         #                 'hop2_deg_mean', 'hop2_deg_std', 'hop2_clust_mean', 'hop2_clust_std']] = (
    #         #     df_struct_no_attr['node'].apply(
    #         #         lambda n: compute_hop_features_fast(n, nbrs_hops_f, clustering, degree)).apply(pd.Series))

    #         df_struct_attr = None

    #     else:  # with_attr == 1:  # return with attr/ no attr version
    #         mean_cosine_hop1, num_sim_attr_hop1, mean_cosine_hop2, num_sim_attr_hop2 = compute_attribute_similarity_scores(
    #             G, attr_matrix)
    #         for node in G.nodes():
    #             if node not in isolated_nodes:
    #                 features[node] = {
    #                     'in_degree': in_degree[node],
    #                     'out_degree': out_degree[node],
    #                     'clustering': clustering[node],
    #                     'pagerank': pagerank[node],
    #                     # 'betweenness': betweenness[node],
    #                     # 'closeness': closeness[node],

    #                     # "nK0": nk0.get(node, 0),
    #                     # "nK1": dict(nk1.get(node, {})),
    #                     # "nK2": dict(nk2.get(node, {})),
    #                     "DS_score": ds_scores.get(node, 0),
    #                     "same_degree_bin_1hop": same1.get(node, 0),
    #                     "same_degree_bin_2hop": same2.get(node, 0),
    #                     "ngram_entropy": entropy_scores.get(node, 0),
    #                     "role_similarity_1hop": role_1.get(node, 0),
    #                     "role_similarity_2hop": role_2.get(node, 0),
    #                     "role_similarity_combined": role_comb.get(node, 0),
    #                     "role_combined_zscore": role_comb_z.get(node, 0),
    #                     "mean_cosine_attr_hop1": mean_cosine_hop1.get(node, 0),
    #                     "num_similar_attr_neighbors_hop1": num_sim_attr_hop1.get(node, 0),
    #                     "mean_cosine_attr_hop2": mean_cosine_hop2.get(node, 0),
    #                     "num_similar_attr_neighbors_hop2": num_sim_attr_hop2.get(node, 0),
    #                     "num_structurally_similar_neighbors": num_sim_struct.get(node, 0)
    #                 }

    #         df_struct_both = pd.DataFrame.from_dict(features, orient='index')
    #         df_struct_both.index.name = 'node'
    #         df_struct_both.reset_index(inplace=True)  # now you have both an index and a 'node' column
    #         df_struct_both = add_comm_feature(df_struct_both, G, is_directed)

    #         # df_struct_both[['hop1_deg_mean', 'hop1_deg_std', 'hop1_clust_mean', 'hop1_clust_std',
    #         #                 'hop2_deg_mean', 'hop2_deg_std', 'hop2_clust_mean', 'hop2_clust_std']] = (
    #         #     df_struct_both['node'].apply(lambda n: compute_hop_features_fast(n, nbrs_hops_f,
    #         #     clustering, degree)).apply(pd.Series))

    #         df_struct_no_attr = df_struct_both.copy()
    #         df_struct_no_attr.drop(columns=['mean_cosine_attr', 'num_similar_attr_neighbors'],
    #                                inplace=True, errors='ignore')
    #         # drop columns of the attributes  + add the same mechanichs in the else etc
    #         df_struct_attr = df_struct_both.copy()

    if is_directed: 
        G = G.to_undirected()  # we convert to undirected for feature extraction -we have above option for directed but in the experiments we will use only undirected for convenience and comparability

    if True: # if we keep the directed option= we switch this to else: ... - so it will be for not directed scenario
        print('if not directed')
        clustering = nx.clustering(G)
        print('after clustering')
        degree = dict(G.degree())
        print('structural feastures')

        node_to_ngrams = extract_degree_ngram_sets(G)
        nk0, nk1, nk2, same1, same2 = compute_nk_features(G)
        ds_scores = diversity_score_blind(G, nk0, nk1, nk2)
        entropy_scores = compute_ngram_entropy_per_node(node_to_ngrams)
        role_1, role_2, role_comb = compute_role_similarity_scores(G, node_to_ngrams)
        # mean_cosine, num_sim_attr = compute_attribute_similarity_scores(G, attr_matrix)
        num_sim_struct = compute_structural_neighbor_similarity(G, node_to_ngrams)
        # hop1_deg_mean, hop1_clust_mean, hop2_deg_mean, hop2_clust_mean = compute_hop_features_fast(G, degree,clustering)
        # hop1_deg_std, ,  hop1_clust_std, hop2_deg_std, , hop2_clust_std
        role_comb_z = compute_z_scores(role_comb)

        if with_attr == 0:  # return version with no attributes - like graph has no node features at all
            for node in G.nodes():
                if node not in isolated_nodes:
                    features[node] = {
                        'degree': degree[node],
                        'clustering': clustering[node],
                        'pagerank': pagerank[node],
                        'kcore': kcore.get(node, 0), 
                        'eigenvector': eigen.get(node, 0),
                        # 'betweenness': betweenness[node],
                        # 'closeness': closeness[node],  
                        "DS_score": ds_scores.get(node, 0),
                        "same_degree_bin_1hop": same1.get(node, 0),
                        "same_degree_bin_2hop": same2.get(node, 0),
                        "ngram_entropy": entropy_scores.get(node, 0),
                        "role_similarity_1hop": role_1.get(node, 0),
                        "role_similarity_2hop": role_2.get(node, 0),
                        "role_similarity_combined": role_comb.get(node, 0),
                        "role_combined_zscore": role_comb_z.get(node, 0),
                        "num_structurally_similar_neighbors": num_sim_struct.get(node, 0)
                    }

            df_struct_no_attr = pd.DataFrame.from_dict(features, orient='index')
            df_struct_no_attr.index.name = 'node'
            df_struct_no_attr.reset_index(inplace=True)  # now we have both an index and a 'node' column
            print('got to comm feature')
            df_struct_no_attr = add_comm_feature(df_struct_no_attr, G, is_directed)
            df_struct_attr = None

        else:  # with_attr == 1: # return with attr/ no attr but features on the attributes
            mean_cosine_hop1, num_sim_attr_hop1, mean_cosine_hop2, num_sim_attr_hop2 = compute_attribute_similarity_scores(
                G, attr_matrix)
            for node in G.nodes():
                if node not in isolated_nodes:
                    features[node] = {
                        'degree': degree[node],
                        'clustering': clustering[node],
                        'pagerank': pagerank[node],
                        'kcore': kcore.get(node, 0),
                        'eigenvector': eigen.get(node, 0),
                        "DS_score": ds_scores.get(node, 0),
                        "same_degree_bin_1hop": same1.get(node, 0),
                        "same_degree_bin_2hop": same2.get(node, 0),
                        "ngram_entropy": entropy_scores.get(node, 0),
                        "role_similarity_1hop": role_1.get(node, 0),
                        "role_similarity_2hop": role_2.get(node, 0),
                        "role_similarity_combined": role_comb.get(node, 0),
                        "role_combined_zscore": role_comb_z.get(node, 0),
                        "mean_cosine_attr_hop1": mean_cosine_hop1.get(node, 0),
                        "num_similar_attr_neighbors_hop1": num_sim_attr_hop1.get(node, 0),
                        "mean_cosine_attr_hop2": mean_cosine_hop2.get(node, 0),
                        "num_similar_attr_neighbors_hop2": num_sim_attr_hop2.get(node, 0),
                        "num_structurally_similar_neighbors": num_sim_struct.get(node, 0)
                    }

            df_struct_both = pd.DataFrame.from_dict(features, orient='index')
            df_struct_both.index.name = 'node'
            df_struct_both.reset_index(inplace=True)  # now we have both an index and a 'node' column
            #
            print('comm feature now')
            df_struct_both = add_comm_feature(df_struct_both, G, is_directed)
            print('finish comm')

            df_struct_no_attr = df_struct_both.copy()
            # no attributes of the features themselves but with features on the attributes
            # df_struct_no_attr.drop(columns=['mean_cosine_attr', 'num_similar_attr_neighbors'],
            #                        inplace=True)  #drop columns of the attributes  + add the same mechanichs in the
            #                        else etc
            df_struct_attr = df_struct_both.copy()

    # adding the attributes features of the node:
    if with_attr == 1 and df_struct_attr is not None:
        print('adding features to attributed')
        nodes_to_keep = df_struct_attr['node'].to_numpy()
        sub_attr = attr_matrix[nodes_to_keep, :]  # rows of exactly these nodes
        if attr_col_names is None:
            attr_col_names = [str(i) for i in range(sub_attr.shape[1])]
        feat_cols = [f"feat_{c}" for c in attr_col_names]
        dense = sub_attr.toarray() if hasattr(sub_attr, "toarray") else np.asarray(sub_attr)
        if np.all(np.mod(dense, 1) == 0):
            dense = dense.astype(np.int32)
        feat_df = pd.DataFrame(dense, columns=feat_cols, index=df_struct_attr.index)
        df_struct_attr = pd.concat([df_struct_attr, feat_df], axis=1)

    return df_struct_attr, df_struct_no_attr


def one_hot_categorical(X):
    # integer codes (0 = missing) to one-hot for the attribute cosine features
    S = sparse.csr_matrix(X).toarray().astype(np.int64)
    blocks = []
    for j in range(S.shape[1]):
        codes = np.unique(S[:, j][S[:, j] > 0])
        if len(codes) == 0:
            continue
        blocks.append(sparse.csr_matrix((S[:, j][:, None] == codes[None, :]).astype(np.float32)))
    return sparse.hstack(blocks).tocsr() if blocks else sparse.csr_matrix((S.shape[0], 0))


def transform_graph(G, X_attr=None, cols=None, feature_type="numeric"):
    # X_attr rows need to match the graph's integer node IDs (0, ..., n-1).
    # in case of categorical attributes: positive integer codes and 0 for missing.
    if X_attr is None:
        return generate_all_structural_features(G, None, with_attr=0)

    if cols is None:
        cols = [str(i) for i in range(X_attr.shape[1])]
    if len(cols) != X_attr.shape[1]:
        raise ValueError("Number of attribute names must match the number of columns in X_attr")

    if feature_type == "categorical":
        X_cos = one_hot_categorical(X_attr)
        if X_cos.shape[1] == 0:
            raise ValueError("No observed categorical attribute values in X_attr")
    else:
        X_cos = sparse.csr_matrix(X_attr, dtype=np.float32)

    df_attr, df_noattr = generate_all_structural_features(
        G, X_cos, with_attr=1,
        attr_col_names=None if feature_type == "categorical" else cols
    )

    # restoring the original categorical attributes, not the one-hot columns
    if feature_type == "categorical":
        df_attr = df_attr[
            [c for c in df_attr.columns if not c.startswith("feat_")]
        ].copy()

        codes = sparse.csr_matrix(X_attr).toarray().astype(np.int64)
        codes = codes[df_attr["node"].to_numpy()]
        for j, c in enumerate(cols):
            df_attr[f"feat_{c}"] = codes[:, j]

    return df_attr, df_noattr


# # usage example:
# if __name__ == "__main__":
#     random.seed(42)
#     np.random.seed(42)

#     G = nx.karate_club_graph()

#     _, df = transform_graph(G)

#     print(df.head())
#     df.to_csv("g2ta_output.csv", index=False)

