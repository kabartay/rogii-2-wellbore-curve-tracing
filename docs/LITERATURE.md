# Literature

Published approaches to separating curves in raster plots and logs, read from abstracts and summaries on
2026-12-03 (web search; papers not run here). "Relevance" ties each one to our measured losses (DESIGN D11-D15,
FINDINGS F3, F5). This competition's own discussions and notebooks are not public (Code tab disabled).

| Work | Idea | Relevance |
|---|---|---|
| VeerNet (J. Imaging 2023, [PMC10381386](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10381386/)) | Raster well-log digitisation: segment curves from the grid with an attention U-Net, then classify and digitise the curves of one track | The same task; per-curve classification is closest to a curve-identity output (IDEAS N4). Reported accuracy figures differ between secondary sources: check the paper before quoting |
| LineFormer (ICDAR 2023, [arXiv 2305.01837](https://arxiv.org/abs/2305.01837), [code](https://github.com/TheJaeLal/LineFormer)) | Line-chart extraction as instance segmentation: one mask per line, and masks may overlap, so two lines on the same pixels get two masks | Exactly our merge case (F5: curves share a stroke). Our pipeline gives every pixel to one curve; the shared-stroke split (D15) duplicates shared chains, the tracer-side version of overlapping masks. A full instance model is a large change (N4) |
| Liu et al., "Intersection to Overpass" (CVPRW 2019, [paper](https://vims.cis.udel.edu/plantquant/Liu_Intersection_to_Overpass_Instance_Segmentation_on_Filamentous_Structures_With_an_CVPRW_2019_paper.pdf)) | Filament instance segmentation with six orientation-specific output branches: crossing filaments land in different branches, so they are not cut into fragments at junctions | A cheap network change (N5 in IDEAS): predict the curve map per tangent-orientation bin; junction pairing then uses the bins instead of skeleton directions. Does not separate curves that run on the same stroke in the same direction |
| DODN (Pattern Recognition 2023, [Lancaster eprint](https://eprints.lancs.ac.uk/224588/1/1-s2.0-S0031320323007252-main.pdf)) | Centreline map plus per-pixel orientation and distance to the centreline; graph cut for connectivity (roads, cracks, veins) | Orientation and distance channels as extra network outputs, same family as N5 |
| DeepBranchTracer (AAAI 2024, [arXiv 2402.01187](https://arxiv.org/abs/2402.01187)) | Iterative tracing with learned direction and radius | Tracing step by step through junctions; slower, for later |
| Topology-driven vectorisation of line drawings ([Disney Research](https://la.disneyresearch.com/wp-content/uploads/Topology-Driven-Vectorization-of-Line-Drawings-Paper.pdf)) | Choose the stroke configuration at a junction from the drawing's global topology, not a local pixel window | Supports deciding splits by group topology (D15) rather than per-junction direction rules, which failed on zigzag curves (D7) |
| US9911210B1 ([patent](https://patents.google.com/patent/US9911210)) | Raster-log digitisation with an image-guided shortest path between user points; handles close and interfering curves | Shortest-path tracing between a curve's known ends: an option for gaps and shared strokes |
| LineEX (WACV 2023), ChartDETR (2023, [arXiv 2308.07743](https://arxiv.org/abs/2308.07743)), ChartLine (2024, [PMC11548359](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11548359/)) | Keypoints grouped per line (LineEX, by legend), DETR-style per-element keypoints (ChartDETR), feature-pyramid curve tracing (ChartLine) | Legend matching does not apply to logs; keypoint grouping is what our tracer does with skeleton chains |

## Takeaways for this entry

1. Overlapping instances are the known hard case of line extraction (LineFormer, Liu et al.); our measurements say
   the same (F5).
2. Orientation-binned network outputs (Liu et al., DODN) are the cheapest network-side change aimed at junctions:
   proposed as N5 in IDEAS.
3. Decide curve identity from topology over the whole group, not one junction at a time (topology-driven
   vectorisation), which is what the shared-stroke split does (D15).
