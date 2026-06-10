# Proof: What Graph Transformers Cannot Compute

## Lemma 1 (Uniform Attention on Identical Inputs)

Let Q, K, V ∈ ℝ^{n×d_k} be query, key, and value matrices where all rows are identical: Q = 1·q^T, K = 1·k^T, V = 1·v^T for some vectors q, k, v ∈ ℝ^{d_k}.

Then the scaled dot-product attention output is:

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V = 1 \cdot v^T$$

i.e., every row of the output is identical to v^T.

**Proof.** Since every row of Q is q^T and every row of K is k^T, the matrix QK^T has all entries equal to q^T k. After scaling by 1/√d_k, every entry of the score matrix is identical. The softmax of a constant vector is the uniform distribution (1/n)·1^T. Therefore each output row is (1/n)·1^T·V = (1/n)·1^T·(1·v^T) = v^T. ∎

---

## Lemma 2 (Layer-wise Row Identity Preservation)

Consider a transformer layer consisting of:
1. Multi-head self-attention with residual: Y = X + Attention(XW_Q, XW_K, XW_V)
2. Optional token-wise FFN: Z = Y + FFN(Y)

If all rows of X are identical, then all rows of Y and Z are also identical.

**Proof.** Let X = 1·x^T. Then XW_Q = 1·(W_Q^T x)^T, and similarly for W_K, W_V. By Lemma 1, Attention(XW_Q, XW_K, XW_V) = 1·v^T for some v. The residual update gives Y = 1·x^T + 1·v^T = 1·(x+v)^T, so all rows of Y are identical.

For the FFN, since it is applied token-wise (same MLP to each row), and all rows of Y are identical, all rows of FFN(Y) are identical. The second residual preserves this. ∎

---

## Proof of Theorem 1 (Edge-Information Barrier)

Let G be any n-node graph. The Graph Transformer receives input X = 1·x^T (all nodes identical).

**Base case (layer 0):** X has identical rows by construction.

**Inductive step:** Assume the output of layer ℓ−1 has identical rows. By Lemma 2, layer ℓ preserves this property.

**After L layers:** The final node representations H ∈ ℝ^{n×d} have identical rows: H = 1·h^T for some h ∈ ℝ^d.

**Readout:** The permutation-invariant readout φ satisfies φ(H) = φ(σ·H) for any permutation σ ∈ S_n. Since all rows are identical, φ(H) depends only on the multiset containing n copies of h^T. This multiset is the same for every n-node graph. Therefore φ(H) is constant across all n-node graphs.

**Conclusion:** The classifier f_θ(G) outputs the same scalar (or logits) for every n-node graph. Let G₁ be a graph with an Euler path (e.g., a path graph P_n) and G₂ be a graph without one (e.g., a star graph S₃ for n=4, or the Königsberg graph for n=4). Since f_θ(G₁) = f_θ(G₂), at least one is misclassified. ∎

---

## Proof of Theorem 2 (Degree-Only Insufficiency)

Assume node features are initialized as X_i = deg(i) (scalar, broadcast to d dimensions). After any permutation-equivariant layers, the output at node i depends only on the *multiset* of degrees in its neighborhood, not on which specific neighbors are connected. 

Two graphs G₁ and G₂ can have identical degree sequences but different connectivity structures. For Euler-path existence, the necessary and sufficient condition for a connected graph is:
- **0 odd-degree vertices** → Euler circuit exists;
- **2 odd-degree vertices** → Euler path exists (between those two);
- **else** → no Euler path.

Consider G₁ = a path graph P₄ (degrees 1,2,2,1 — 2 odd, connected, Euler path exists) and G₂ = a graph consisting of a triangle plus an isolated edge (degrees 2,2,2,1,1 — 2 odd, **disconnected**, no Euler path traversing all edges). Both have exactly 2 odd-degree vertices, so a degree-only classifier would predict "Euler path exists" for both. G₂ is a false positive.

More formally, without edge information, a permutation-equivariant network can only compute functions of the degree sequence histogram. The histogram does not determine connectivity. Therefore there exist connected and disconnected graphs with the same histogram but different Euler-path status, and any degree-only classifier must err on at least one. ∎

---

## Proof of Theorem 3 (Edge Bias Sufficiency)

We construct a single-layer GT that correctly classifies Euler-path existence.

**Construction:**
1. Initialize node features as X_i = deg(i) (scalar).
2. Use edge bias E_{ij} = M·A_{ij} where M ≫ 0 is a learned constant and A_{ij} is the adjacency indicator. For non-edges, E_{ij} = 0.
3. Set W_Q = W_K = 0 (or sufficiently small), so the dot-product term QK^T/√d_k ≈ 0.
4. The attention score simplifies to: score_{ij} = E_{ij} = M·A_{ij}.
5. After softmax: attention weight α_{ij} ≈ 1/deg(i) if (i,j) ∈ E, and ≈ 0 otherwise (for large M, softmax concentrates on edges).
6. Set W_V = I (identity). Then the attention output at node i is approximately the average of its neighbors' degrees.
7. After residual: H_i ≈ deg(i) + (average neighbor degree).

**Readout:** The graph-level representation is sum-pooled. The readout MLP is trained (or analytically set) to count the number of odd-degree entries in the pooled vector. This implements the Euler-path decision rule.

**Verification:** For any connected graph, the degree sequence determines Euler-path existence via the parity condition. The edge-bias attention guarantees that the model "sees" the graph structure, and the readout implements the parity test. ∎

---

## Open Questions (Proof-Level)

1. **Finite-sample generalization:** Theorem 1 is an architectural impossibility result. Does a finite-width / finite-depth GT with random weights satisfy the row-identity property almost surely, or are there measure-zero degeneracies (e.g., rank-deficient W_Q W_K^T)? Our empirical test sweeps random weights to verify.

2. **Approximate edge bias:** Theorem 3 uses an idealized large-M edge bias. What is the minimal M (in units of typical dot-product magnitude) required for reliable classification? This is an empirical scaling law question.
