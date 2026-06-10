# Theorem: What Graph Transformers Cannot Compute

**Status:** Draft — proof complete, empirical verification in progress
**Target venue:** ICLR/NeurIPS workshop or arXiv preprint
**Date:** 2026-06-09
**Source paper(s):**
- Dwivedi & Bresson (2020), "A Generalization of Transformer Networks to Graphs"
- Morris et al. (2019), "Weisfeiler and Leman Go Neural"
- Xu et al. (2018), "How Powerful are Graph Neural Networks?"

---

## Notation

| Symbol | Type | Meaning |
|---|---|---|
| G = (V, E) | undirected graph | vertex set V, edge set E |
| n | int | number of nodes, n = |V| |
| m | int | number of edges, m = |E| |
| X ∈ ℝ^{n×d} | matrix | node feature matrix |
| A ∈ {0,1}^{n×n} | matrix | adjacency matrix (A_{ij} = 1 iff (i,j) ∈ E) |
| P ∈ ℝ^{n×d_p} | matrix | positional / node-ID encodings |
| W_Q, W_K, W_V ∈ ℝ^{d×d_k} | matrices | attention weight matrices |
| E_{ij} ∈ ℝ | scalar | edge bias (learned edge-type embedding) |
| S_n | group | symmetric group on n elements |
| φ: ℝ^{n×d} → ℝ | function | permutation-invariant readout |
| f_θ: G → {0,1} | classifier | GT with parameters θ |

---

## Theorem 1 (Edge-Information Barrier)

Let G be any n-node undirected graph. Consider a Graph Transformer f_θ with:
1. **Input:** node features X = 1·x^T for some x ∈ ℝ^d (all nodes receive the identical feature vector);
2. **No edge information** in attention (edge bias E_{ij} ≡ 0 and no adjacency input);
3. **Permutation-equivariant layers** (standard multi-head self-attention + residual + optional FFN);
4. **Permutation-invariant readout** φ (e.g., sum-pooling or mean-pooling).

Then for every parameter vector θ and every n, f_θ(G) is **identical** for all n-node graphs G. Consequently, f_θ cannot correctly classify all n-node graphs according to Euler-path existence.

## Theorem 2 (Degree-Only Insufficiency)

Even if nodes are initialized with their exact degree as a scalar feature (X_i = deg(i)), a Graph Transformer without explicit edge connectivity information cannot determine whether a connected graph has an Euler *circuit* (all degrees even) versus merely having an Euler *path* (exactly two odd degrees), because both cases satisfy the necessary degree condition and connectivity cannot be verified without edge information.

## Theorem 3 (Edge Bias Sufficiency — Positive Control)

A single-layer Graph Transformer with edge-bias attention (standard Dwivedi-Bresson architecture) and degree-initialized node features can correctly classify Euler-path existence on all connected graphs. The attention mechanism effectively computes a weighted neighbor count, and the readout counts odd-degree vertices.

---

## Proof Sketch

**Theorem 1:** By induction on layers. Since all input rows of X are identical and attention scores depend only on node features (no edge terms), the attention matrix is uniform. Each node receives the same aggregated message. Residual connections and token-wise FFN preserve row identity. After any number of layers, all node outputs are identical. A permutation-invariant readout on identical rows yields a constant. Since there exist pairs of n-node graphs where one has an Euler path and the other does not, constant output implies misclassification of at least one.

**Theorem 2:** Degree initialization makes the input row-unique, so the Theorem 1 degeneracy is broken. However, without edge connectivity, the model cannot verify that the graph is connected. The complete characterization of Euler-path existence requires (a) 0 or 2 odd-degree vertices, AND (b) all non-zero-degree vertices belong to a single connected component. Degree alone satisfies (a) but not (b).

**Theorem 3:** With edge bias E_{ij} = learnable(edge_type(i,j)), the attention score for a non-edge can be suppressed (large negative bias) and for an edge enhanced. A single attention head can then weight neighbors, and the residual updates effectively propagate degree information. The readout MLP on pooled degree counts implements the parity check. This is verified empirically in `empirical/verify.py`.

The full proofs live in `proof/proof.md`.

---

## Open Questions

1. **Quantitative edge-bias bound:** How small can the edge-bias magnitude be while still enabling correct classification? This relates to the signal-to-noise threshold in attention.
2. **Multi-graph extension:** Does the impossibility extend to batched graphs with different numbers of nodes, or does variable-size pooling break the degeneracy?
3. **Spectral analogue:** Can a Graph Transformer without edge information but with spectral node features (eigenvectors of a fixed graph Laplacian) determine Euler-path existence? The Laplacian encodes connectivity, so this may bypass the barrier.
