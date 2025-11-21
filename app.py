import streamlit as st
import pandas as pd
import numpy as np
import pickle
import networkx as nx
import heapq
import matplotlib.pyplot as plt

# =================================================
# 1. LOAD DATA
# =================================================

@st.cache_data
def load_metr_df():
    df = pd.read_hdf("data/METR-LA.h5", key="df")
    return df


@st.cache_data
def load_adj_pickle():
    """
    Your adj_METR-LA.pkl file contains:
    [
       sensor_ids (list of strings),
       sensor_id_to_ind (dict),
       adj_mx (numpy matrix)
    ]
    """
    with open("data/adj_METR-LA.pkl", "rb") as f:
        data = pickle.load(f, encoding="latin1")

    sensor_ids = data[0]            # list of sensor ID strings
    sensor_id_to_ind = data[1]      # mapping sensor_id -> index
    adj_mx = data[2]                # adjacency matrix (numpy array)

    return sensor_ids, sensor_id_to_ind, adj_mx


@st.cache_data
def build_graph_and_stats():
    df = load_metr_df()
    sensor_ids, sensor_id_to_ind, adj_mx = load_adj_pickle()

    # Reindex df to match sensor ID order
    df = df[sensor_ids]

    # Build directed graph
    G = nx.DiGraph()
    for sid in sensor_ids:
        G.add_node(sid)

    N = adj_mx.shape[0]
    for i in range(N):
        for j in range(N):
            if adj_mx[i, j] > 0:
                u = sensor_ids[i]
                v = sensor_ids[j]
                G.add_edge(u, v, distance=1.0)

    # Mean and variance of speeds per sensor
    mean_speed = df.mean(axis=0).to_dict()
    var_speed = df.var(axis=0).to_dict()

    return G, df, mean_speed, var_speed, sensor_ids


@st.cache_data
def compute_layout(sensor_ids, adj_mx):
    """Compute a 2D layout for graph visualization."""
    G = nx.DiGraph()
    for sid in sensor_ids:
        G.add_node(sid)
    N = adj_mx.shape[0]
    for i in range(N):
        for j in range(N):
            if adj_mx[i, j] > 0:
                G.add_edge(sensor_ids[i], sensor_ids[j])
    # Spring layout (nice generic layout)
    pos = nx.spring_layout(G, seed=42)
    return pos


# =================================================
# 2. COST MODELS
# =================================================

def time_cost(distance, speed):
    return distance / max(speed, 0.1)

def fuel_cost(distance, fuel_factor):
    return fuel_factor * distance

def stochastic_cost(var_speed, stoch_factor):
    return stoch_factor * var_speed

def risk_cost(mean_speed):
    return 1.0 / max(mean_speed, 0.1)

def combined_cost(c_time, c_fuel, c_stoch, c_risk, alpha):
    return alpha * (c_time + c_fuel + c_stoch) + (1 - alpha) * c_risk


# =================================================
# 3. ADVANCED A* IMPLEMENTATION
# =================================================

def advanced_astar(
    G,
    df_speeds,
    mean_speed,
    var_speed,
    start_node,
    goal_node,
    start_time,
    alpha,
    fuel_factor,
    stoch_factor,
    diversity_edges=None
):
    if diversity_edges is None:
        diversity_edges = set()

    # Heuristic (simple zero heuristic)
    def h(_):
        return 0.0

    # Priority queue: (f, g, node, time, path)
    frontier = []
    heapq.heappush(frontier, (0.0, 0.0, start_node, start_time, [start_node]))

    visited = {}
    T = df_speeds.shape[0]

    while frontier:
        f, g, node, t, path = heapq.heappop(frontier)

        if node == goal_node:
            return path, g

        state = (node, t % T)
        if state in visited and visited[state] <= g:
            continue
        visited[state] = g

        for nbr in G.successors(node):
            dist = G[node][nbr].get("distance", 1.0)

            t_next = (t + 1) % T
            speed_val = df_speeds.iloc[t_next][nbr]

            c_time = time_cost(dist, speed_val)
            c_fuel = fuel_cost(dist, fuel_factor)
            c_stoch = stochastic_cost(var_speed[nbr], stoch_factor)
            c_risk = risk_cost(mean_speed[nbr])

            base_cost = combined_cost(c_time, c_fuel, c_stoch, c_risk, alpha)

            penalty = 0.0
            if (node, nbr) in diversity_edges:
                penalty = base_cost * 5.0

            step_cost = base_cost + penalty

            g_new = g + step_cost
            f_new = g_new + h(nbr)

            new_path = path + [nbr]
            heapq.heappush(frontier, (f_new, g_new, nbr, t_next, new_path))

    return None, float("inf")


def find_k_diverse_paths(
    G,
    df_speeds,
    mean_speed,
    var_speed,
    start_node,
    goal_node,
    start_time,
    alpha,
    fuel_factor,
    stoch_factor,
    K,
):
    paths = []
    diversity_edges = set()

    for _ in range(K):
        path, cost = advanced_astar(
            G, df_speeds, mean_speed, var_speed,
            start_node, goal_node, start_time,
            alpha, fuel_factor, stoch_factor,
            diversity_edges
        )

        if path is None:
            break

        paths.append((path, cost))

        # Add edges to diversity set
        for i in range(len(path) - 1):
            diversity_edges.add((path[i], path[i+1]))

    return paths


# =================================================
# 4. STREAMLIT UI
# =================================================

st.title("🚀 Advanced METR-LA A* Pathfinder")
st.markdown(
"""
This app demonstrates **time-dependent, fuel-aware, stochastic, multi-criteria A\***
using the **METR-LA traffic dataset**.

- Costs change with **time** (traffic speeds)
- Includes **fuel cost**, **uncertainty**, and **risk**
- Computes **K diverse paths** instead of just one
"""
)

with st.spinner("Loading dataset and graph..."):
    G, df_speeds, mean_speed, var_speed, sensor_ids = build_graph_and_stats()
    # Re-load adjacency to compute layout
    sensor_ids_adj, sensor_id_to_ind, adj_mx = load_adj_pickle()
    pos = compute_layout(sensor_ids_adj, adj_mx)

st.success("Dataset & Graph Loaded Successfully ✔")

# -----------------------------
# NODE SELECTION
# -----------------------------
st.subheader("1. Select Nodes & Start Time")
start_node = st.selectbox("Start Sensor", sensor_ids, index=0)
goal_node = st.selectbox("Goal Sensor", sensor_ids, index=1)
start_time = st.slider("Start Time Index", 0, df_speeds.shape[0] - 2, 0)

# -----------------------------
# COST MODEL SETTINGS
# -----------------------------
st.subheader("2. Cost Model Settings")

alpha = st.slider("α: Time/Fuel/Stochastic vs Risk", 0.0, 1.0, 0.7)
fuel_factor = st.slider("Fuel Factor", 0.0, 5.0, 1.0)
stoch_factor = st.slider("Stochastic Factor", 0.0, 5.0, 1.0)
K = st.slider("Number of Diverse Paths", 1, 3, 1)

# -----------------------------
# RUN SEARCH
# -----------------------------
paths = []
if st.button("Run A* Pathfinding"):
    with st.spinner("Computing optimal paths..."):
        paths = find_k_diverse_paths(
            G, df_speeds, mean_speed, var_speed,
            start_node, goal_node, start_time,
            alpha, fuel_factor, stoch_factor, K
        )

    if not paths:
        st.error("No path found.")
    else:
        st.success(f"Found {len(paths)} path(s).")


# -----------------------------
# VISUALIZATION OF PATHS
# -----------------------------
if paths:
    st.subheader("3. Path Visualizations")

    for idx, (path, cost) in enumerate(paths, start=1):
        st.markdown(f"### Path {idx}")
        st.write(f"Total Cost: `{cost:.4f}`")
        st.write("Node sequence:")
        st.write(path)

        # --- Simple sequence plot (node index vs step) ---
        node_indices = [sensor_ids.index(n) for n in path]
        steps = list(range(len(node_indices)))

        fig1, ax1 = plt.subplots()
        ax1.plot(steps, node_indices, marker='o')
        ax1.set_title(f"Path {idx} – Node Index vs Step")
        ax1.set_xlabel("Step")
        ax1.set_ylabel("Sensor Index")
        st.pyplot(fig1)

        # --- Graph view with highlighted path ---
        st.markdown(f"**Graph View for Path {idx}**")

        # Create list of path edges
        path_edges = [(path[i], path[i+1]) for i in range(len(path) - 1)]

        fig2, ax2 = plt.subplots(figsize=(6, 6))
        # Draw all nodes/edges lightly
        nx.draw_networkx_edges(G, pos, ax=ax2, width=0.5, alpha=0.3)
        nx.draw_networkx_nodes(G, pos, ax=ax2, node_size=10, alpha=0.5)

        # Highlight path edges thicker
        nx.draw_networkx_edges(
            G, pos,
            edgelist=path_edges,
            ax=ax2,
            width=2.5
        )

        # Highlight start/goal
        nx.draw_networkx_nodes(
            G, pos,
            nodelist=[start_node],
            ax=ax2,
            node_size=80
        )
        nx.draw_networkx_nodes(
            G, pos,
            nodelist=[goal_node],
            ax=ax2,
            node_size=80
        )

        ax2.set_title(f"Graph Layout – Path {idx} Highlighted")
        ax2.axis("off")
        st.pyplot(fig2)

        # --- Simple step "animation" slider ---
        st.markdown(f"**Step-wise View for Path {idx}**")
        step_idx = st.slider(
            f"Step for Path {idx}",
            0, len(path) - 1, 0,
            key=f"step_slider_{idx}"
        )
        current_node = path[step_idx]
        st.write(f"At step `{step_idx}`, agent is at sensor `{current_node}`")

        fig3, ax3 = plt.subplots(figsize=(6, 6))
        # Draw background graph lightly
        nx.draw_networkx_edges(G, pos, ax=ax3, width=0.5, alpha=0.2)
        nx.draw_networkx_nodes(G, pos, ax=ax3, node_size=10, alpha=0.3)

        # Draw full path edges faint
        nx.draw_networkx_edges(
            G, pos,
            edgelist=path_edges,
            ax=ax3,
            width=1.0,
            alpha=0.4
        )

        # Draw visited sub-path up to step_idx brighter
        partial_path_nodes = path[:step_idx+1]
        partial_edges = [(partial_path_nodes[i], partial_path_nodes[i+1])
                         for i in range(len(partial_path_nodes)-1)]

        nx.draw_networkx_edges(
            G, pos,
            edgelist=partial_edges,
            ax=ax3,
            width=3.0
        )

        nx.draw_networkx_nodes(
            G, pos,
            nodelist=[current_node],
            ax=ax3,
            node_size=100
        )

        ax3.set_title(f"Path {idx} – Position at Step {step_idx}")
        ax3.axis("off")
        st.pyplot(fig3)

    # Optional: speed visualization for the chosen nodes
    st.subheader("4. Speed Time-Series for Path Nodes")
    time_start = st.slider(
        "Time window start index",
        0, df_speeds.shape[0] - 50, 0
    )
    window = 50
    time_end = time_start + window
    st.write(f"Showing speeds from t = {time_start} to t = {time_end}")

    # Show average speed per node in first path over the selected window
    first_path_nodes = paths[0][0]
    sub_df = df_speeds.iloc[time_start:time_end][first_path_nodes]

    fig4, ax4 = plt.subplots()
    ax4.plot(sub_df.index, sub_df.mean(axis=1))
    ax4.set_title("Average Speed over Time (First Path Nodes)")
    ax4.set_xlabel("Time Index")
    ax4.set_ylabel("Speed")
    st.pyplot(fig4)
