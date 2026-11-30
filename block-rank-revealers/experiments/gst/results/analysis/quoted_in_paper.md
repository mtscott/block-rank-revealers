# What the paper's section on gate set tomography states, recomputed

From 51 fits; first data-generating model = replicate 0, with all four orders at budgets [250, 500, 1000, 2000, 3000, 4000]. TVDs are in units of 10⁻³, as in the table.

- Pool: 15,402 candidates, 7,554 single-edge and 7,848 multi-edge; 1,540 held out, 13,862 selectable; 1,548 parameters; 4,000 shots.
- "At every budget the two quantities rank the rules alike: the two pivot rules, then a random order, then the shortest circuits": True.
- Block greedy at 500: 2.40. The shortest order: 250: 25.30, 500: 15.61, 1000: 9.00, 2000: 6.20, 3000: 4.52, 4000: 3.20. Largest shortest budget it beats or ties: 4000.
- Block greedy at 1000: 1.60. The random order: 250: 6.13, 500: 3.65, 1000: 2.70, 2000: 1.93, 3000: 1.62, 4000: 1.46. Largest random budget it beats or ties: 3000.
- The 4000 shortest candidates have at most 7 layers. (Not in the paper: the deepest candidate has 38.)
- Single-edge circuits among the first 250: block-Frobenius 223, block greedy 84.
- Eigenvalues above α⁻² at 250: block-Frobenius 790, block greedy 1,376.
- Block ranks: single-edge [3, 4], multi-edge [7]. (Not in the paper: the information matrix of all 13,862 candidates has rank 1,530.)
- Table caption, standard error of a held-out mean: 1.7% to 4.5% of its value.
- Horizontal line of the figure, sampled frequencies from 4,000 shots: 13.1.
- Replicate 1 has fits at: block greedy [250, 500, 1000, 2000, 3000]; block-Frobenius QRCP [500, 1000, 2000, 3000]; random order (mean of two) [250, 500, 1000, 2000]; shortest circuits [250, 500, 1000, 2000].
- Replicate 1 against replicate 0: largest relative difference 17.8%.
- Fit left out as failed: replicate 1, 250 circuits, frobenius; held-out TVD 95.
