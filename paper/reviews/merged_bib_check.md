# Bibliography check: paper/references.bib (27 keys)

Every entry exists. 26 are correct as written. 1 needs a cosmetic fix. No entry is NOT FOUND or UNREACHED.

| key | status | source page you opened | exact correction needed (if FIX) | does the citation fit |
|---|---|---|---|---|
| adler2024complexity | OK | arxiv.org/abs/2409.15318 | none | (2024) Yes: a superposition-capacity paper, cited in the superposition list. |
| agarwal2026multivectors | OK | arxiv.org/abs/2608.21494 | none | Yes. It shows an exponential separation between single-vector and multi-vector retrieval, which supports "multi-vector representations are more expressive". |
| barbier2017amp | OK | arxiv.org/abs/1503.08040 (DOI); Crossref search (IEEE TIT 63(8):4894-4927, 2017) | none (arXiv title has "capacity-achieving" with a hyphen; the IEEE title matches the bib) | (2017) Yes. |
| chen2017manyaccess | OK | arxiv.org/abs/1607.01048; Crossref search (IEEE TIT 63(6):3516-3539, 2017, DOI 10.1109/TIT.2017.2668391) | none | (2017) Yes. |
| emukpere2026brittle | OK | arxiv.org/abs/2602.24143 and the arXiv HTML full text (Table 5) | none | Yes, and the specific claim is accurate. Table 5 (SmolVLA only, full random placement) shows success of 2% with 5 objects, 2% with 2 objects and 15% with 1. The text says "Reducing the number of objects from five to two does not improve instruction-conditioned success." "For one of their policies" is right: the ablation is SmolVLA only. |
| frady2018sequence | OK | arxiv.org/abs/1803.00412; Crossref 10.1162/NECO_A_01084 (Neural Computation 30(6):1449-1513, 2018) | none | (2018) Yes. |
| goswami2026worlddp | OK | arxiv.org/abs/2606.08775 (v2 is dated Oct 2026) | none | Yes. WorldDP uses an object-centric world model to choose subgoals, so it counts as a slot/object world model used for planning. It plans with an object-centric world model rather than strictly with slots, but that is close enough. |
| hanni2024computation | OK | arxiv.org/abs/2408.05451; mlanthology.org (booktitle "ICML 2024 Workshops: MI") | none required. Optionally use booktitle "ICML 2024 Workshop on Mechanistic Interpretability". | (2024) Yes. |
| ivanitskiy2026superposition | OK | arxiv.org/abs/2608.27540 | none | Yes. It gives recovery guarantees for sparse features in an overcomplete dictionary with a bias-adjusted ReLU readout, which answers "which widths permit readout". The readout is ReLU with a bias, not purely linear, but it fits the sentence. |
| jayaram2026lowerbounds | OK | arxiv.org/abs/2607.20393 | none | Yes. These are dimension lower bounds for single-vector MAX-IP embeddings, which supports "single-vector embeddings have analogous dimension limits". |
| jayaram2026mv | OK | arxiv.org/abs/2606.23475 (sole author) | none | Yes. It proves multi-vector (Chamfer) embeddings are more expressive than single-vector ones. |
| joseph2012least | OK | Crossref 10.1109/TIT.2012.2184847 (IEEE TIT 58(5):2541-2557, 2012, Joseph then Barron); arxiv.org/abs/1006.3780 | none. The arXiv version lists the authors as Barron, Joseph and titles it "..., Reliable at Rates up to Capacity". The bib follows the IEEE version, which is the right choice. | (2012) Yes. |
| joseph2014fast | OK | Crossref 10.1109/TIT.2013.2289865 (IEEE TIT 60(2):919-942, 2014) | none | (2014) Yes. |
| li2026ballbox | OK | arxiv.org/abs/2610.11744 (submitted 2026-10-08) | none | Mostly. It derives the dimension thresholds for computing Boolean gates with one threshold layer on superposed features. That fits "which widths permit ... readout", though the readout is a threshold rather than strictly linear. |
| nazirjonov2026betterslots | OK | arxiv.org/abs/2608.12078; worldmodels-rlc.github.io (in the accepted-papers list of "Model-Based RL in the Era of Generative World Models", RLC 2026) | none. The arXiv page does not mention the venue, but the workshop site confirms it. Optionally add "2026" to the booktitle. | Yes. Slot-based world models for visual MPC planning. |
| rush2017amp | OK | arxiv.org/abs/1501.05892; Crossref 10.1109/TIT.2017.2649460 (IEEE TIT 63(3):1476-1500, 2017) | none | (2017) Yes. |
| syed2026lowerbounds | OK | arxiv.org/abs/2605.08377 | none | Yes. These are embedding-dimension lower bounds for the universality of Deep Sets and Janossy pooling, matching "how wide a sum-pooled state must be to represent every set function". |
| vakhitov2026comet | FIX (cosmetic) | arxiv.org/abs/2606.14418 | Title on arXiv is "Causal Object-centric Models for Planning with Monte Carlo Tree Search" (lower-case "c"). Change `Object-Centric` to `Object-centric`, or keep it as a deliberate house style. | Yes. COMET runs MCTS in a latent space split into object slots. |
| vompa2026accessibility | OK | arxiv.org/abs/2609.09556 | none | Yes, an exact match: high-probability bounds on the dimension needed for linear recovery of superposed features. |
| wainwright2009limits | OK | arxiv.org/abs/math/0702301; Crossref 10.1109/TIT.2009.2032816 (IEEE TIT 55(12):5728-5741, 2009) | none | (2009) Yes. |
| zhou2026impossibility | OK | arxiv.org/abs/2605.05066 and the arXiv HTML (Fano's inequality in the abstract, Lemma 12 and the conclusion) | none | Yes in appendix.tex: "used Fano's inequality to bound key-value recall from fixed-size sequence-model states" is accurate (the bound is about poly(d)/log V pairs). Weaker in main.tex, which lists it among the sources of "standard" information-theoretic tools. A 2026 single-author preprint is not a source of standard tools. Consider moving it out of that list or rewording to "applied recently by". |
| bangachev2026dimensionality | OK | arxiv.org/abs/2605.23556 | none | Yes. It gives margin-based embedding-dimension results (about margin^-2 log n, and O(k log(n/k)) for k-sparse relevance), so "give margin versions" fits. |
| donoho2005nonneg | OK | Crossref search (PNAS 102(27):9446-9451, 2005, DOI 10.1073/pnas.0502269102); PMC1172251 | none. Optionally add doi = {10.1073/pnas.0502269102}. | (2005) Not checked; not a 2026 entry. |
| donoho2009counting | OK | geodesic.mathdoc.fr BibTeX export (J. Amer. Math. Soc. 22(1):1-53, 2009, DOI 10.1090/S0894-0347-08-00600-0) | none. Optionally add the DOI. | (2009) Not checked; not a 2026 entry. |
| vinyals2015pointer | OK | papers.nips.cc/paper/5866-pointer-networks and its metadata JSON (NeurIPS 28, pp. 2692-2700) | none | (2015) Yes: pointer outputs over entities. |
| vinyals2019grandmaster | OK | Crossref 10.1038/s41586-019-1724-z (Nature 575(7782):350-354, 2019; first 10 authors match); nature.com article page | none | (2019) Yes: AlphaStar uses pointer outputs over units. |
| wang2026r2k | OK | arxiv.org/abs/2601.20844 | none | Yes. The minimal embeddable dimension depends on k, not m (2k suffices), and the authors attribute practical limits to learnability, matching "dimension 2k suffices in exact arithmetic and attribute observed limits to learnability". |

Notes:
- Some fetches were rate-limited at first (Crossref, dblp). All were confirmed on a retry or from another source, so nothing is UNREACHED.
- Possible wording point (not a bib error): in appendix.tex, ivanitskiy and li2026ballbox are grouped under "which widths permit linear readout". Those two use ReLU/threshold readouts. "Simple readout" or "linear or threshold readout" would be more precise.
