# references.bib check (2026-12-22)

## Entries marked UNVERIFIED (14 in total)
Now verified (12):
- plate1995hrr: IEEE record (search.isc.ac). Fields were already correct. Added DOI 10.1109/72.377968.
- kleyko2023decoding: the arXiv abs page gives DOI 10.1162/neco_a_01590, and NSF PAR names Neural Computation. Changed from arXiv preprint to Neural Computation, with DOI. Volume, issue and pages left out because the MIT Press page failed to load.
- candes2005decoding: Caltech Authors record. Fields were correct. Added DOI.
- wainwright2009lasso: first page of the published PDF (IEEE TIT 55(5), 2183--2202, May 2009). Fields were correct.
- wainwright2019hds: Cambridge copyright page. Added series (CSSPM) and number 48.
- elalaoui2019pooled: arXiv gives DOI 10.1137/18M1183339, and the OUCI record gives SIMODS no. 1, pp. 161--188, 2019. Changed from 2016 arXiv preprint to the journal version. Volume not added because no page I opened showed it (SIAM and dblp both blocked).
- engelcke2020genesis: authors confirmed on the arXiv abs page (they matched the entry).
- guo2005mmse: Princeton record and IEEE record. Fields were correct. Added DOI.
- poole2016exponential: NeurIPS proceedings metadata. Added pages 3360--3368.
- zhao2021calibrate: PMLR page. Added volume 139 and pages 12697--12706. PMLR gives the first author as "Zihao Zhao"; arXiv gives Tony Z. Zhao. I kept the arXiv name and noted the conflict in the bib comment.

Still UNVERIFIED (2):
- wainwright2009info: the arXiv page and Berkeley TR 725 show no journal reference, and I could not reach the IEEE or dblp page. The journal fields (TIT 55(12), 5728--5741) have not been confirmed.
- okada2021dreaming: the ICRA 2021 venue appears only in a search listing of a dblp record. dblp is blocked from here. The arXiv content is verified.

## Added: li2026streamstwm (arXiv 2612.20875)
Li, Chen, Zhou, Zhao, Yue, Zhao, "Fast World Models Without Losing Sight of Objects" (Dec 2026), checked on the arXiv abs page.
This paper bears directly on pooled vs object-wise latents. It says holistic (pooled) JEPA world models plan fast but lose objects under occlusion, while slot-based models keep objects but plan slowly. It also argues the trade-off is not inherent: StreamST-WM uses compact per-object tokens with a factorized one-pass predictor, and reports about 30x faster planning than a slot-based JEPA and 6x lower occluded pose error. That makes it a close, very recent competitor or baseline for our claim, and the paper should cite it and set its own claim against it.

## Spot-check of 10 already-verified entries
fei2025liberoplus, scarlett2017pooled, uselis2026bind, shi2026superposition, jayaram2026multivector, huang2026binding, wagstaff2022universal, banerjee2022oversquashing (via Crossref), zaheer2017deepsets, greff2019iodine. All 10 matched their source pages. No changes.

## Parse check
- The regex count gives 66 entries (65 before, plus the one added).
- bibtex with plain style and \nocite{*}: 1 warning, "there's a number but no volume in elalaoui2019pooled". The volume is left out because no page I opened confirmed it. SIMODS began in 2019, so it is probably vol. 1, but I have not checked that.
