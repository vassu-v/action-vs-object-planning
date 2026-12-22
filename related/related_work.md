# Related work map — "When Pooling Fails" rebuild

Compiled 2026-12-22. "Verified" means the linked page (arXiv abstract, proceedings page, publisher/Crossref record) was opened and the citation fields checked against it. Items I could not open are marked **[unverified]**.

Notation used below: N = objects present, M = size of the known object dictionary, d = embedding dimension.

---

## 0. Most important positioning finding (read first)

The core result planned for the rebuild — recovering *which* N of M known objects are present from their pooled vector needs d ≳ N log(M/N), with a separation between what the representation holds and what a simple (linear / goal-blind) decoder can read out — **is already proved in closely related forms**. The rebuild should present it as an application and sharpening of known results to agent grounding, not as a new theorem:

1. **Garg, Kleinberg & Peng (COLT 2026)** show that representing m features with k-sparse inputs needs about k log(m/k) neurons if decoding can be nonlinear (classic compressed sensing), but Θ̃(k² log m) neurons if decoding must be *linear*. That is the representation-vs-decoder split. For us, mean pooling is a linear representation of an N-sparse indicator over M objects, so their bounds apply almost directly.
2. **Arora, Khodak, Saunshi & Vodrahalli (ICLR 2018)** already argue that sums of word embeddings act as compressed-sensing measurements of the bag of words (RIP with d ≈ T log V), and **Summers-Stay, Sutor & Li (2018)** measure how many words can be recovered exactly from a summed vector at d = 100/300/600.
3. **Bangachev, Bresler, Kogan & Polyanskiy (NeurIPS 2026 spotlight per author page)** prove that d = O(k log(n/k)) is *necessary and sufficient* for margin Θ(k^{-1/2}) in k-sparse retrieval, using compressed sensing and RIP. The margin plays the role of the noise or precision assumption.
4. **Clarkson, Ubaru & Yang (JAIR 2026)** give d = O(k log(n/δ)) for set membership in bundled (summed) vector-symbolic representations. **Kleyko et al. (2023)** compare decoders (codebook readout, explaining away, LASSO) for summed codebook vectors.

**Precision caveat that reviewers will raise.** With exact real arithmetic and no noise, a set of N items can be encoded injectively in O(N) dimensions, and arguably even in fewer: see Wagstaff et al.'s discontinuous constructions, Wang et al.'s "R^{2k} is large enough", and the 2Nd+1 upper bound from Dym & Gortler. So the N log(M/N) scaling only holds under explicit assumptions: noise, finite precision or margin, random or incoherent embeddings, or efficient decoding. The theorem statement must say which.

**"Slots escape it" is now contested.** Lost in the Slots (NeurIPS 2026) finds that slot representations do *worse* than dense patch tokens with LLMs. Kapl et al. (ICML 2026) find that object-centric models do *better* under limited data or compute. The safe claim: *any per-object token set* (slots or dense patches) avoids the single-vector ceiling. Single-vector pooling does not.

---

## 1. Set functions, pooling expressivity, single-vector limits

**Zaheer, M., Kottur, S., Ravanbakhsh, S., Póczos, B., Salakhutdinov, R., Smola, A. J. (2017). Deep Sets. NeurIPS 30.**
Link: https://papers.nips.cc/paper/6931-deep-sets (verified; arXiv 1703.06114)
Shows that permutation-invariant functions can be written as ρ(Σφ(x)) (sum decomposition), with a proof for countable domains.
Position: this is the starting point. Note that the decomposition says nothing about how large the latent dimension must be, and that gap is what we quantify.
Old-paper note: the old text says Zaheer et al. "proved that any permutation-invariant function decomposes as…". Qualify this. The general proof covers countable domains, and Wagstaff et al. show the uncountable case needs discontinuous maps.

**Wagstaff, E., Fuchs, F., Engelcke, M., Posner, I., Osborne, M. A. (2019). On the Limitations of Representing Functions on Sets. ICML, PMLR 97:6487–6494.**
Link: https://proceedings.mlr.press/v97/wagstaff19a.html (verified)
For continuous φ and ρ, the latent dimension must be at least the maximum set size for universal representation. Fixed-dimension constructions are highly discontinuous.
Position: this is the closest classic lower bound (latent ≥ N). Our bound differs in two ways: the set is drawn from a known finite dictionary, and the requirement is identification under noise, which gives N log(M/N). State both results and explain why they differ.

**Wagstaff, E., Fuchs, F. B., Engelcke, M., Osborne, M. A., Posner, I. (2022). Universal Approximation of Functions on Sets. JMLR 23(151):1–56.**
Link: https://jmlr.org/papers/v23/21-0730.html (verified)
With one latent dimension fewer than needed, some functions can be approximated no better than a constant. Deep Sets is the most efficient form of Janossy pooling.
Position: cite it next to the 2019 paper for the sharp worst-case failure and for the Janossy framing.

**Wang, P., Yang, S., Li, S., Wang, Z., Li, P. (2024). Polynomial Width is Sufficient for Set Representation with High-dimensional Features. ICLR 2024.**
Link: https://proceedings.iclr.cc/paper_files/paper/2024/hash/e55b33430e344a1ee23710415b1c9d87-Abstract-Conference.html (verified; arXiv 2307.04001)
Width poly(N, D) suffices for exact sum-decomposable representation with linear+power or linear+exponential embedding layers, and the paper gives a lower bound for the power layer.
Position: these are upper bounds for *learned* φ. Our ceiling applies to a fixed or given embedding read out under noise. Make this distinction explicit so it does not look like a contradiction.

**Zweig, A., Bruna, J. (2022). Exponential Separations in Symmetric Neural Networks. NeurIPS 35.**
Link: https://proceedings.neurips.cc/paper_files/paper/2022/hash/d65befe6b80ecf7f180b4def503d7776-Abstract-Conference.html (verified; arXiv 2206.01266)
Constructs a symmetric function that relational (pairwise) networks approximate efficiently but DeepSets needs width exponential in N and D to approximate.
Position: this supports "pooling first, then decode" being weaker than architectures that keep pairwise or per-object structure.

**Sved, A., Nambiar, A., Siegel, J. W. (2026). Embedding Dimension Lower Bounds for Universality of Deep Sets and Janossy Pooling. arXiv:2605.08377.**
Link: https://arxiv.org/html/2605.08377v1 (verified, HTML v1)
Uses a Borsuk–Ulam argument to prove that Deep Sets needs latent dimension ≥ d(n−1), which matches the 2nd+1 upper bound up to constants. Also gives k-ary Janossy bounds.
Position: this is the newest and tightest continuous-universality bound. Ours is a different regime (finite dictionary, identification under noise), so cite it to show awareness of the 2026 state of the art.

**Amir, T., Gortler, S., Avni, I., Ravina, R., Dym, N. (2023). Neural Injective Functions for Multisets, Measures and Graphs via a Finite Witness Theorem. NeurIPS 36, 42516–42551.**
Link: https://proceedings.neurips.cc/paper_files/paper/2023/hash/84b686f7cc7b7751e9aaac0da74f755a-Abstract.html (verified; arXiv 2306.06529)
With analytic non-polynomial activations, moments of neural networks give injective multiset functions, and the number of moments needed is optimal up to a factor of 2.
Position: this is the injectivity upper bound. We need to explain why injectivity in exact arithmetic is not enough for grounding, which raises Hölder stability (Davidson & Dym, ICLR 2025, listed on Dym's page but not opened) and noise robustness.

**Xu, K., Hu, W., Leskovec, J., Jegelka, S. (2019). How Powerful are Graph Neural Networks? ICLR 2019.**
Link: https://arxiv.org/abs/1810.00826 (verified)
Sum aggregation is injective on multisets of countable features, while mean and max pooling are not. Introduces GIN.
Position: mean pooling cannot distinguish multisets with the same proportions. This is a separate failure from the dimension ceiling and should be stated separately.

**Talhi, M., Wolf, A., Monod, A. (2026). Breaking Symmetry Bottlenecks in GNN Readouts. arXiv:2602.05950.**
Link: https://www.arxiv.org/abs/2602.05950 (verified; v1 5 Feb 2026, cs.LG, no venue listed)
Uses representation theory to show that linear permutation-invariant readouts (sum/mean) project node embeddings onto the permutation-fixed component, which discards information however expressive the encoder is. Proposes projector-based nonlinear readouts.
Position: same thesis as ours ("the readout, not the encoder, is the bottleneck") for graphs. Our contribution is a quantitative dimension threshold and the agent-grounding consequence. Cite it prominently.

**Ennadir, S., Zólyomi, L., Smirnov, O., Wang, T., Pertoft, J., Cornell, F., Cao, L. (2025). Pool Me Wisely: On the Effect of Pooling in Transformer-Based Models. NeurIPS 2025.**
Link: https://arxiv.org/abs/2510.03339v1 (verified, 7 authors). The NeurIPS 2025 venue is confirmed by the Microsoft Research page https://www.microsoft.com/en-us/research/?p=1153538, which lists 6 names plus one blank entry.
Gives closed-form expressivity bounds for Transformers with common pooling methods and an empirical comparison across vision, NLP and time-series tasks.
Position: this is the closest "pooling is an architectural decision" paper in the transformer setting. Our setting asks a different question: identifying set members, not separating similar inputs.

**Yehudai, G., Kaplan, H., Dar, G., Rassin, R., Ghandeharioun, A., Geva, M., Globerson, A. (2026). When Can Transformers Count to n? UAI 2026, PMLR 337:7838–7855.**
Link: https://proceedings.mlr.press/v337/yehudai26a.html (verified; arXiv 2407.15160)
Finds a phase transition: exact token counting is possible when d ≥ vocabulary size, and when the vocabulary exceeds d the token representations interfere.
Position: this is a dimension-vs-vocabulary threshold of the same kind as ours, in a counting task. Cite it as a parallel result. Note the year: the arXiv version is from 2024, but the venue is UAI 2026.

**Weller, O., Boratko, M., Naim, I., Lee, J. (2026). On the Theoretical Limitations of Embedding-Based Retrieval. ICLR 2026.**
Link: https://www.arxiv.org/abs/2508.21038 (verified; "Accepted to ICLR'26")
Bounds the number of top-k subsets a single-vector embedding can return by its dimension (via sign-rank), and introduces the LIMIT dataset on which strong embedders fail.
Position: this is the retrieval analogue of our claim ("single vector cannot carry all subsets"). It is contested; see the next two entries.

**Wang, Z., Yin, H., Liu, L., Tong, H., Song, Y., Wong, G., See, S. (2026?). ℝ^{2k} is Theoretically Large Enough for Embedding-based Top-k Retrieval. arXiv:2601.20844.**
Link: https://arxiv.org/html/2601.20844v2 (verified HTML; venue and date not shown on the page)
Shows that the minimal embeddable dimension is Θ(k), independent of m, in exact arithmetic. In the "centroid" setting, where the query is the mean of its answers, the bound is O(k² log m). The authors argue the limits come from learnability, not geometry.
Position: **this is a direct threat to any "pure geometry" ceiling.** Our assumptions (noise, margin, fixed embeddings, mean-of-members query) must be explicit. Their centroid result, O(k² log m), resembles our pooled-vector setting and matches the Garg et al. linear-decoding rate.

**Bangachev, K., Bresler, G., Kogan, J., Polyanskiy, Y. (2026). Is Dimensionality a Barrier for Retrieval Models? arXiv:2605.23556.**
Link: https://arxiv.org/html/2605.23556v1 (verified). NeurIPS 2026 spotlight per https://bangachevkiril.github.io.
Proves that near-optimal margin is achievable in dimension logarithmic in data size, and that for k-sparse relevance d = O(k log(n/k)) is necessary *and* sufficient for margin Θ(k^{-1/2}). Uses compressed sensing and RIP.
Position: **closest technical match** to our planned bound, including the role of margin (robustness). We must cite it and state what is new: the pooled set of object embeddings as the query, agent grounding, and goal-conditioned decoding.

**Jayaram, R. (2026). Multi-Vector Embeddings are Provably More Expressive than Single Vector Embeddings. arXiv:2606.23475.**
Link: https://arxiv.org/pdf/2606.23475 (verified)
Proves a lower bound of (ε²m)^{Ω(1/ε)} on the single-vector dimension needed to approximate multi-vector Chamfer similarity.
Position: this supports "keep per-object vectors" (multi-vector, like slots) over single-vector pooling, from the retrieval side.

**Hara, T., Kurita, H., Imaizumi, M., Inui, K., Yokoi, S. (2026). Why Mean Pooling Works: Quantifying Second-Order Collapse in Text Embeddings. arXiv:2604.27398.**
Link: https://arxiv.org/html/2604.27398v1 (verified; date inferred as 2026 from acknowledgments)
Mean pooling discards second-order statistics. Modern encoders are robust to this collapse because token embeddings concentrate within each text.
Position: a useful counterpoint. Mean pooling works when the members are similar (concentrated) and fails when we need individual identity. Grounding is the second case.

**Zhang, Y., Hare, J., Prügel-Bennett, A. (2019). Deep Set Prediction Networks. NeurIPS 32.**
Link: https://papers.nips.cc/paper/8584-deep-set-prediction-networks (verified; arXiv 1906.06565)
Decodes a set from a single feature vector by gradient descent through a set encoder.
Position: this is an existing "set decoder from a pooled vector". Our theory sets a limit on what any such decoder can recover.

## 2. Superposition, binding, VSA / holographic capacity

**Garg, N., Kleinberg, J., Peng, K. (2026). How Many Features Can a Language Model Store Under the Linear Representation Hypothesis? COLT 2026, PMLR 336:5358–5376.**
Link: https://proceedings.mlr.press/v336/garg26a.html (verified; arXiv 2602.11246)
For m features and k-sparse inputs: O(k log(m/k)) dimensions with nonlinear decoding, a lower bound of Ω((k²/log k) log(m/k)) and an upper bound of O(k² log m) with linear decoding.
Position: **must cite as the source of the representation-vs-linear-decoder separation.** Our "goal-blind decoder" result should be framed as an instance or extension of it, for example by adding goal-conditioning, which turns linear readout into query-dependent readout.

**Shi, D., Li, X., Han, A., Hernández-Lobato, J. M. (2026). Feature Superposition in Neural Networks: From Theory to Practice. arXiv:2609.06862.**
Link: https://arxiv.org/pdf/2609.06862 (verified; date inferred)
A survey organized by decoder class, summarizing m = O(k log(d/k)) for sparse decoders and the Garg et al. bound for linear readout.
Position: cite it as the up-to-date survey, and use its decoder-class taxonomy for our "representation vs decoder" section.

**Elhage, N., Hume, T., Olsson, C., et al. (16 authors) (2022). Toy Models of Superposition. arXiv:2209.10652.**
Link: https://arxiv.org/abs/2209.10652 (verified)
Networks store more sparse features than dimensions, with interference, and the paper explicitly connects this to compressed sensing.
Position: this is the empirical origin of the superposition framing. Our pooled vector is a superposition of N object features.

**Arora, S., Khodak, M., Saunshi, N., Vodrahalli, K. (2018). A Compressed Sensing View of Unsupervised Text Embeddings, Bag-of-n-Grams, and LSTMs. ICLR 2018.**
Link: https://www.iclr.cc/virtual/2018/poster/96 (verified poster page)
Sums of word vectors are "information-preserving linear measurements" of bag-of-n-grams, and GloVe/word2vec form good sensing matrices. In the associated Princeton report, RIP holds with d ≈ T log(V)/ε² (https://www.cs.princeton.edu/techreports/2018/007.pdf, opened, Lemma C.0.2).
Position: **prior art for "a pooled vector of known items is a compressed-sensing measurement".** Must cite. Our addition: objects in an agent's state, the grounding threshold, and goal-conditioned readout.

**Summers-Stay, D., Sutor, P., Li, D. (2018). Representing Sets as Summed Semantic Vectors. arXiv:1809.08823.**
Link: https://arxiv.org/pdf/1809.08823 (verified; venue not stated on the page) — **[venue unverified]**
Sparse decomposition recovers set members from summed word vectors: about 11, 41 and 97 terms at d = 100, 300 and 600 with a 10k vocabulary. Clustered sets are easier to recover.
Position: this is direct empirical prior art for set decoding from sums. Their numbers can calibrate our predicted thresholds.

**Plate, T. A. (1995). Holographic Reduced Representations. IEEE Transactions on Neural Networks 6(3):623–641.** — **[unverified: PDF link failed to load; fields from standard citation]**
Search result: https://redwood.berkeley.edu/wp-content/uploads/2020/08/Plate-HRR-IEEE-TransNN.pdf
Analyzes the capacity of superposed and bound vectors and their clean-up memory.
Position: this is the classic capacity analysis of superposed vectors, and the lineage our bound belongs to.

**Frady, E. P., Kleyko, D., Sommer, F. T. (2018). A Theory of Sequence Indexing and Working Memory in Recurrent Neural Networks. Neural Computation 30(6):1449–1513.**
Link: https://api.crossref.org/works/10.1162%2FNECO_A_01084 (verified Crossref; arXiv 1803.00412)
A capacity theory for retrieving items from superposed distributed codes.
Position: this is the information-theoretic capacity of superposition codes (bits per dimension). Our identification threshold is a special case of that kind of analysis.

**Kleyko, D., Bybee, C., Huang, P.-C., Kymn, C. J., Olshausen, B. A., Frady, E. P., Sommer, F. T. (2023). Efficient Decoding of Compositional Structure in Holistic Representations. arXiv:2305.16873 (Neural Computation, 2023 — venue [unverified]).**
Link: https://ar5iv.labs.arxiv.org/html/2305.16873 (verified content)
Compares 10 decoders for summed codebook vectors. LASSO and hybrid decoders reach 1.26–1.40 bits per dimension, beating classic codebook readout.
Position: **this shows the decoder matters as much as the code.** Our "goal-blind decoder vs representation limit" split should cite it.

**Clarkson, K. L., Ubaru, S., Yang, E. (2026). Capacity Analysis of Vector Symbolic Architectures. Journal of Artificial Intelligence Research 86.**
Link: https://jair.org/index.php/jair/article/view/18335 (verified; arXiv 2301.10352)
Gives dimension bounds for set membership and intersection in MAP-I/MAP-B/sparse VSAs: dimension O(k log(d/δ)) suffices for membership testing of a bundle of size k from d symbols. Connects to sketching and Bloom filters.
Position: this is the Bloom-filter-style analysis requested in the brief. Cite it for the achievability side.

**Thomas, A., Dasgupta, S., Rosing, T. (2021). A Theoretical Perspective on Hyperdimensional Computing. JAIR 72:215–249.**
Link: https://www.jair.org/index.php/jair/article/view/12664 (verified)
A theory review of HD computing, including incoherence-based capacity of bundling.
Position: cite it as background for bundling capacity.

**Feng, J., Steinhardt, J. (2024). How do Language Models Bind Entities in Context? ICLR 2024.**
Link: https://proceedings.iclr.cc/paper_files/paper/2024/hash/9d1b7fc578c0d2d6431fc26d736ecaf3-Abstract-Conference.html (verified)
Finds "binding ID" vectors in LMs.
Position: this is empirical binding in LLMs. It is relevant for the LLM-agent extension.

**Huang, L., Li, Y., Salehi, S., Chang, Y., Soni, A., Kording, K. (2026). Formalizing the Binding Problem. ICML 2026, PMLR 306:46958–46975.**
Link: https://proceedings.mlr.press/v306/huang26y.html (verified; arXiv 2606.03976)
An information-theoretic definition of binding information, with a probe comparing ViT [CLS] (pooled summary) against spatial tokens.
Position: very close in spirit. They ask whether binding survives the summary token. We bound how much *identity* can survive a pooled vector.

**Uselis, A., Koishigarina, D., Oh, S. J. (2026). How can embedding models bind concepts? arXiv:2605.31503.**
Link: https://arxiv.org/html/2605.31503v1 (verified, partial read)
CLIP scene embeddings decompose additively into object representations. Binding generalizes when the binding function has low complexity.
Position: this is empirical evidence that a real single-vector embedding behaves like a sum of object vectors, which supports our modelling assumption.

**Greff, K., van Steenkiste, S., Schmidhuber, J. (2020). On the Binding Problem in Artificial Neural Networks. arXiv:2012.05208.**
Link: https://arxiv.org/abs/2012.05208 (verified)
A survey that frames segregation, representation and composition.
Position: this is the conceptual frame for why a single pooled vector fails at binding.

## 3. Sparse recovery, group testing, pooled data

**Candès, E., Tao, T. (2005). Decoding by Linear Programming. IEEE Trans. Inf. Theory 51(12):4203–4215.**
Link: https://arxiv.org/abs/math/0502327 (verified arXiv; the journal fields come from the standard citation — **[journal fields unverified]**)
Introduces RIP and exact recovery by ℓ1 minimization.

**Donoho, D. L. (2006). Compressed Sensing. IEEE Trans. Inf. Theory 52(4):1289–1306. doi:10.1109/TIT.2006.871582.**
Link: https://scilit.com/publications/26530109a6d84fbfaf61f78a8bb1baaf (verified volume, issue, pages, DOI)
Shows that k-sparse signals can be recovered from O(k log(n/k)) measurements.

**Wainwright, M. J. (2009a). Sharp Thresholds for High-Dimensional and Noisy Sparsity Recovery Using ℓ1-Constrained Quadratic Programming (Lasso). IEEE Trans. Inf. Theory 55(5):2183–2202.**
Link: https://arxiv.org/abs/math/0605740 (verified arXiv, which carries the earlier title "Sharp thresholds for high-dimensional and noisy recovery of sparsity". Journal fields **[unverified]**)
For Gaussian designs, Lasso support recovery has a sharp threshold at n ≈ 2k log(p−k).

**Wainwright, M. J. (2009b). Information-Theoretic Limits on Sparsity Recovery in the High-Dimensional and Noisy Setting. IEEE Trans. Inf. Theory 55(12):5728–5741.**
Link: https://arxiv.org/abs/math/0702301 (verified arXiv; journal fields **[unverified]**)
Gives necessary conditions that *any* decoder must satisfy, whatever its computational cost.
Position for 3.x: **cite (2009b) for the decoder-independent lower bound and (2009a) or Tropp–Gilbert for achievability.** Our representation limit is the 2009b-type bound applied with the object-embedding matrix as the design.

**Tropp, J. A., Gilbert, A. C. (2007). Signal Recovery From Random Measurements Via Orthogonal Matching Pursuit. IEEE Trans. Inf. Theory 53(12):4655–4666. doi:10.1109/TIT.2007.909108.**
Link: https://authors.library.caltech.edu/9490 (verified)
OMP recovers k-sparse signals from O(k log n) random measurements.
Position: OMP is a natural goal-blind greedy decoder for the experiments.

**Wainwright, M. J. (2019). High-Dimensional Statistics: A Non-Asymptotic Viewpoint. Cambridge University Press.** — already cited in the old paper. **[not re-opened; standard]**

**Scarlett, J., Cevher, V. (2017). Phase Transitions in the Pooled Data Problem. NeurIPS 30.**
Link: https://papers.nips.cc/paper/6641-phase-transitions-in-the-pooled-data-problem (verified; arXiv 1710.06766)
Each pooled test reports how many items of each label are in the pool. The paper finds an exact asymptotic threshold on the number of tests and a sharp success/failure transition, and noise makes the problem much harder.
Position: **closest in spirit**. A pooled embedding is like one noisy "test" with d real-valued outcomes. Their setting has labels on all items and many tests; ours has one pooled vector with d linear measurements of an N-sparse indicator. Cite it, and explain that our problem is the "one pool, high-dimensional readout" version.

**El Alaoui, A., Ramdas, A., Krzakala, F., Zdeborová, L., Jordan, M. I. (2016/2019). Decoding from Pooled Data: Sharp Information-Theoretic Bounds. arXiv:1611.09981; SIAM J. Math. Data Sci. 2019.**
Link: https://www.arxiv.org/pdf/1611.09981 (verified arXiv content). The SIMODS 2019 venue comes from a dblp search hit — **[journal fields unverified]**.
Uniqueness of the planted solution holds once m > γ* n / log n, with γ bracketed by entropy terms.
Position: cite it with Scarlett & Cevher.

**Aldridge, M., Johnson, O., Scarlett, J. (2019). Group Testing: An Information Theory Perspective. Foundations and Trends in Communications and Information Theory 15(3–4). (2nd edition 2026.)**
Link: https://arxiv.org/abs/1902.06002 (verified; v4 dated 14 May 2026, which lists a new DOI 10.1108/FTCIT-11-2025-0150)
Note the title: "Information *Theory* Perspective", not "Information-Theoretic".
Position: this is the standard reference for the counting bound, about k log(n/k) tests, which is the same scaling as ours.

## 4. Object-centric learning and world models

**Locatello, F., Weissenborn, D., Unterthiner, T., Mahendran, A., Heigold, G., Uszkoreit, J., Dosovitskiy, A., Kipf, T. (2020). Object-Centric Learning with Slot Attention. NeurIPS 2020.**
Link: https://arxiv.org/abs/2006.15055 (verified authors; NeurIPS venue standard)

**Burgess, C. P., Matthey, L., Watters, N., Kabra, R., Higgins, I., Botvinick, M., Lerchner, A. (2019). MONet: Unsupervised Scene Decomposition and Representation. arXiv:1901.11390.**
Link: https://arxiv.org/abs/1901.11390 (verified). The old citation is correct.

**Engelcke, M., Kosiorek, A. R., Parker Jones, O., Posner, I. (2020). GENESIS: Generative Scene Inference and Sampling with Object-Centric Latent Representations. ICLR 2020. arXiv:1907.13052.**
Link: https://iclr.cc/virtual/2020/poster/1437 (verified title). The arXiv ID 1907.13052 appeared in search results. The author list is the standard one — **[authors not shown on opened page]**.
**Old-paper error:** cited as "GENESIS: Generative scene isolation and segmentation. arXiv:1907.03964". Both the title and the ID are wrong. arXiv:1907.03964 is an unrelated robotics paper ("Estimating Mass Distribution of Articulated Objects using Non-prehensile Manipulation"), which I verified.

**Greff, K., Lopez Kaufman, R., Kabra, R., Watters, N., Burgess, C., Zoran, D., Matthey, L., Botvinick, M., Lerchner, A. (2019). Multi-Object Representation Learning with Iterative Variational Inference (IODINE). ICML, PMLR 97:2424–2433.**
Link: https://proceedings.mlr.press/v97/greff19a.html (verified)
**Old (Feb 2026) bib error:** it listed the authors as Greff, van Steenkiste, Schmidhuber and the venue in a `journal` field. Both are wrong.

**Dey, P., Sahdev, A., Kashyap, O. M., Babu, R. V. (2026). Lost in the Slots: Revisiting Object-Centric Representations in the era of Foundation Models. NeurIPS 2026 (poster). arXiv:2611.38775.**
Link: https://neurips.cc/virtual/2026/poster/151025 (verified); https://arxiv.org/pdf/2611.38775 (verified; IISc Vision and AI Lab)
With LLMs, slot representations underperform dense DINOv2 patch features. The paper traces this to segregation, information loss in slot encoding, and weak attribute encoding. Mean-pooled patches inside slot masks beat learned slots. Adding more slots (7 → 144) does not close the gap.
Position: **must address it.** It refutes "slots fix it" in its naive form. Their dense features are per-patch tokens, not one pooled vector, so they are consistent with our claim if we phrase the escape as "keep a set of tokens" rather than "use slots". (Note: the arXiv PDF renders the first author as "Privam Dev"; the NeurIPS page gives Priyam Dey.)

**Kapl, F., Karimi Mamaghan, A. M., Seitzer, M., Johansson, K. H., Marr, C., Bauer, S., Dittadi, A. (2026). Are Object-Centric Representations Better at Compositional Generalization? ICML 2026, PMLR 306:55950–55980.**
Link: https://proceedings.mlr.press/v306/kapl26b.html (verified; arXiv 2602.16689)
Object-centric representations beat dense ones on harder compositional splits and with limited data or compute.
Position: cite it as the counterweight to Lost in the Slots.

**Ferraro, S., Nakano, A., Suzuki, M., Matsuo, Y. (2025). When Object-Centric World Models Meet Policy Learning: From Pixels to Policies, and Where It Breaks. arXiv:2511.06136.**
Link: https://arxiv.org/abs/2511.06136v2 (verified)
DLPWM's object latents reconstruct well, but policies trained on them underperform DreamerV3 because of latent drift during multi-object interaction.
Position: slots are necessary but not sufficient, so our claim should be "pooling imposes a ceiling", not "slots solve control".

**Wang, Z., Wang, K., Zhao, L., Stone, P., Bian, J. (2025). Dyn-O: Building Structured World Models with Object-Centric Representations. NeurIPS 2025.**
Link: https://neurips.cc/virtual/2025/loc/san-diego/poster/117215 (verified; arXiv 2507.03298)
An object-centric world model that beats DreamerV3 rollouts on Procgen from pixels.

**Wang, Z., Shi, C., Hu, J., Rohling, K., Martín-Martín, R., Zhang, A., Stone, P. (2026). Factored Latent Action World Models (FLAM). arXiv:2602.16229.**
Link: https://arxiv.org/html/2602.16229 (verified v2, 25 May 2026; UT Austin)
Per-factor latent actions beat monolithic latent-action models on multi-entity scenes.
Position for Dyn-O/FLAM: this is evidence that factored or per-object state helps as entity count grows, which is the regime our threshold predicts.

**Donninelli, A., Panizon, E. (2026). GOLeWM: Learning Object-Centric World Models with Joint Global and Slot Prediction. arXiv:2611.41536.**
Link: https://arxiv.org/pdf/2611.41536 (verified; AREA Science Park; dated 1 Dec 2026)
Planning in slot space reaches 92.9% vs 83.1% in the global embedding, with the largest gap on OGBench-Cube.
Position: a very recent direct global-vs-slot planning comparison. A good empirical citation.

**[unverified — could not open, rate-limited] "Fast World Models Without Losing Sight of Objects", arXiv:2612.20875.** The title suggests direct relevance. Check it before submission.

**Hafner, D., Lillicrap, T., Fischer, I., Villegas, R., Ha, D., Lee, H., Davidson, J. (2019). Learning Latent Dynamics for Planning from Pixels (PlaNet). ICML 2019. arXiv:1811.04551.**
Link: https://arxiv.org/abs/1811.04551 (verified)
**Old (Feb 2026) bib error:** the last author was listed as "Georg Ostrovski". The correct name is James Davidson.

**Hafner, D., Lillicrap, T., Ba, J., Norouzi, M. (2020). Dream to Control: Learning Behaviors by Latent Imagination. ICLR 2020. arXiv:1912.01603.**
Link: https://arxiv.org/abs/1912.01603 (verified)
**Old-paper error:** labelled "(DreamerV2)". This is Dreamer (v1). DreamerV2 is the next entry.

**Hafner, D., Lillicrap, T., Norouzi, M., Ba, J. (2021). Mastering Atari with Discrete World Models (DreamerV2). ICLR 2021. arXiv:2010.02193.**
Link: https://arxiv.org/abs/2010.02193 (verified)

**Hafner, D., Pasukonis, J., Ba, J., Lillicrap, T. (2025). Mastering diverse control tasks through world models (DreamerV3). Nature 640(8059):647–653. doi:10.1038/s41586-025-08744-2. Preprint: "Mastering Diverse Domains through World Models", arXiv:2301.04104.**
Links: https://ideas.repec.org/a/nat/nature/v640y2025i8059d10.1038_s41586-025-08744-2.html (verified fields); https://arxiv.org/abs/2301.04104 (verified)
**Old-paper error:** the title is given as "Mastering diverse domains in world models". Cite the Nature version.

**Okada, M., Taniguchi, T. (2021). Dreaming: Model-based Reinforcement Learning by Latent Imagination without Reconstruction. ICRA 2021. arXiv:2007.14535.**
Link: https://arxiv.org/abs/2007.14535 (content verified through the PDF). ICRA 2021 from dblp record conf/icra/OkadaT21, which I could not open — **[venue page unverified]**.
**Verification of the old claim.** The phrase does appear. The paper says: "Object vanishing is a critical problem of the autoencoding based MBRL from pixels", and "this autoencoding based approach often causes object vanishing, in which the autoencoder fails to perceives key objects" (typo in original). However:
(a) The mechanism is the *pixel reconstruction loss* missing small objects, not pooling across objects.
(b) The five "object vanishing critical" tasks are Cup-catch, Reacher-hard, Finger-turn-hard, UR5-reach and Connector-insert. These are single-target control tasks, not "multi-object manipulation".
**Required fix:** change the old sentence "documented object vanishing in Dreamer on 5 multi-object manipulation tasks" to something like: "reported that reconstruction-based Dreamer can fail to encode small task-relevant objects ('object vanishing') on five manipulation tasks [Okada & Taniguchi 2021]; this is a perceptual-loss failure, distinct from the aggregation ceiling studied here."

## 5. Grounding failures in agents, VLAs and LLMs

**Jiang, S., Cao, J., He, Q., Deng, F., Wu, K., Sun, J., Wang, J., Zhang, Q., Zheng, Q., Song, C., Luo, P., Luo, A. F. (2026). Encoded but Not in Control: Revealing the Grounding Gap in Vision-Language Robot Policies. arXiv:2610.06235.**
Link: https://arxiv.org/abs/2610.06235 (verified)
Linear probes can recover the instructed target, but the policy still picks the scene's default object.
Position: **this is the decoder-side failure.** The information is present in the representation and the policy does not use it. It maps exactly onto our "representation limit vs goal-blind decoder" split. Use it as motivating evidence for that split.

**Emukpere, D., Deffayet, R., Renders, J.-M. (2026). Robust Skills, Brittle Grounding: Diagnosing Restricted Generalization in Vision-Language Action Policies via Multi-Object Picking. arXiv:2602.24143.**
Link: https://arxiv.org/abs/2602.24143 (verified; submitted 27 Feb 2026, cs.RO)
The picking primitive stays reliable while instruction-conditioned success collapses as placement randomization grows (SmolVLA, π0.5).
**Old-paper error:** cited as "Shi, Y., et al. (2025). Robust skills, brittle grounding." The authors and year are wrong and the title is truncated.
Position: this is the same planning-vs-grounding dissociation as our "Archive Dichotomy", in VLAs.

**Fei, S., Wang, S., Shi, J., Dai, Z., Cai, J., Qian, P., Ji, L., He, X., Zhang, S., Fei, Z., Fu, J., Gong, J., Qiu, X. (2025). LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models. arXiv:2510.13626.**
Link: https://arxiv.org/abs/2510.13626v1 (verified)
VLAs collapse under camera and initial-state perturbations, and "tend to ignore language instructions completely".
A CVPR 2026 poster page exists with the title "LIBERO-Plus: A Progressive Robustness Benchmark for Visual-Language-Action Models" (https://cvpr.thecvf.com/virtual/2026/poster/38735). Its authors were not shown, so I could not confirm it is the same paper — **[CVPR version unverified]**.

**Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., Liang, P. (2024). Lost in the Middle: How Language Models Use Long Contexts. TACL 12:157–173. doi:10.1162/tacl_a_00638.**
Link: https://aclanthology.org/2024.tacl-1.9/ (verified bib). The old citation is correct.
Position: an analogy only. It is a position effect in attention, not pooling, so do not present it as evidence of the pooling ceiling.

## 6. Other references in the old paper (checked)

| Old citation | Status |
|---|---|
| Andrychowicz et al. 2017 HER, NeurIPS | fine (not re-opened) |
| Banerjee et al. 2022 oversquashing, Allerton | verified: Banerjee, Karhadkar, Wang, Alon, Montúfar; 58th Allerton, pp. 1–8; doi:10.1109/ALLERTON49937.2022.9929363. The old reference is split across two lines in the PDF; rejoin it |
| Brown et al. 2020 GPT-3, NeurIPS | fine (standard) |
| Coradeschi & Saffiotti 2003, RAS 43(2–3):85–96 | verified (Crossref) |
| Cover & Thomas 2006; Fano 1961; Kullback & Leibler 1951 | standard; fine |
| Guo, Shamai, Verdú 2005, IEEE TIT 51(4):1261–1282 | arXiv cs/0412108 verified; journal fields standard |
| Harnad 1990, Physica D 42:335–346 | verified |
| Poole et al. 2016, NeurIPS | verified authors (arXiv 1606.05340) |
| Zhao et al. 2021 Calibrate Before Use, ICML | verified authors (arXiv 2102.09690) |
| Shi et al. 2025 | WRONG (see §5) |
| Hafner 2020 "(DreamerV2)" | WRONG label (see §4) |
| Hafner 2023 DreamerV3 title | WRONG title; Nature 2025 version exists |
| Engelcke 2019 GENESIS | WRONG title and arXiv ID |
| Okada & Taniguchi 2021 | phrase real; "multi-object" claim and mechanism misattributed |
| Threshold d/(2(N*−1)) = log N* | log base unstated. With natural log, d = 64 gives N* ≈ 13–14, not the ~12 in the table. Fix or replace with the N log(M/N) statement |

Older Feb 2026 draft bib (doble-blind/references.bib) also contains placeholders that must not survive into any version: `li2025worldmodelbench` (arXiv:2501.00001 looks fabricated), `feng2025webevolver`, `zheng2025placeholder`, `mei2025placeholder`, `li2025online`. The code citation `vassu2026code` names "Vassu V" while the paper names a different author, so make it consistent, or anonymize it for double-blind review.
