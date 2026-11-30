# Tables for the `ideal` SPAM case
51 fits used; 1 left out as failed (replicate 1, 250 circuits, frobenius).

## Mean held-out TVD (×10⁻³), replicate 0
| Circuits | block greedy | block-Frobenius QRCP | random order (mean of two) | shortest circuits |
|---|---:|---:|---:|---:|
| 250 | 3.46 | 4.07 | 6.13 | 25.30 |
| 500 | 2.40 | 2.40 | 3.65 | 15.61 |
| 1000 | 1.60 | 1.68 | 2.70 | 9.00 |
| 2000 | 1.26 | 1.21 | 1.93 | 6.20 |
| 3000 | 1.04 | 1.04 | 1.62 | 4.52 |
| 4000 | 0.92 | 0.92 | 1.46 | 3.20 |

Ratio to block greedy, replicate 0
| Circuits | block-Frobenius QRCP | random order (mean of two) | shortest circuits |
|---|---:|---:|---:|
| 250 | 1.18 | 1.77 | 7.31 |
| 500 | 1.00 | 1.52 | 6.49 |
| 1000 | 1.05 | 1.69 | 5.64 |
| 2000 | 0.96 | 1.54 | 4.93 |
| 3000 | 1.00 | 1.56 | 4.35 |
| 4000 | 1.00 | 1.58 | 3.46 |

## Mean held-out TVD (×10⁻³), replicate 1
| Circuits | block greedy | block-Frobenius QRCP | random order (mean of two) | shortest circuits |
|---|---:|---:|---:|---:|
| 250 | 3.26 |  | 6.04 | 26.21 |
| 500 | 2.40 | 2.46 | 3.75 | 14.17 |
| 1000 | 1.79 | 1.78 | 2.63 | 8.67 |
| 2000 | 1.29 | 1.28 | 1.85 | 5.09 |
| 3000 | 1.15 | 1.14 |  |  |

Ratio to block greedy, replicate 1
| Circuits | block-Frobenius QRCP | random order (mean of two) | shortest circuits |
|---|---:|---:|---:|
| 250 |  | 1.85 | 8.05 |
| 500 | 1.02 | 1.56 | 5.90 |
| 1000 | 1.00 | 1.47 | 4.85 |
| 2000 | 1.00 | 1.44 | 3.95 |
| 3000 | 0.99 |  |  |

## Fisher log₁₀-volume at the design point
| Circuits | block greedy | block-Frobenius QRCP | random order (mean of two) | shortest circuits |
|---|---:|---:|---:|---:|
| 250 | 1823.2 | 1448.4 | 985.9 | 565.5 |
| 500 | 2347.7 | 2321.3 | 1402.0 | 806.4 |
| 1000 | 2604.8 | 2603.3 | 1805.1 | 1121.6 |
| 2000 | 2773.8 | 2773.6 | 2186.5 | 1494.6 |
| 3000 | 2852.5 | 2852.4 | 2376.3 | 1770.2 |
| 4000 | 2899.4 | 2899.4 | 2512.3 | 1969.6 |

## Eigenvalues of the unregularized information matrix above the ridge
| Circuits | block greedy | block-Frobenius QRCP | shortest circuits | random order 0 | random order 1 |
|---|---:|---:|---:|---:|---:|
| 250 | 1376 | 790 | 505 | 897 | 910 |
| 500 | 1530 | 1530 | 739 | 1247 | 1264 |
| 1000 | 1530 | 1530 | 1036 | 1404 | 1443 |
| 2000 | 1530 | 1530 | 1348 | 1508 | 1509 |
| 3000 | 1530 | 1530 | 1472 | 1529 | 1525 |
| 4000 | 1530 | 1530 | 1516 | 1530 | 1530 |

## Mean held-out TVD (×10⁻³) by germ-power depth, replicate 0, block greedy
| Circuits | L=1 | L=2 | L=4 | L=8 | L=16 | L=32 |
|---|---:|---:|---:|---:|---:|---:|
| 250 | 1.43 | 1.83 | 2.14 | 2.79 | 4.41 | 7.56 |
| 500 | 1.20 | 1.45 | 1.72 | 2.00 | 3.00 | 4.70 |
| 1000 | 0.77 | 0.89 | 1.10 | 1.33 | 2.01 | 3.21 |
| 2000 | 0.49 | 0.65 | 0.76 | 1.02 | 1.62 | 2.77 |
| 3000 | 0.41 | 0.55 | 0.67 | 0.85 | 1.36 | 2.22 |
| 4000 | 0.38 | 0.52 | 0.61 | 0.75 | 1.14 | 1.98 |

## Mean held-out TVD (×10⁻³) by germ-power depth, replicate 0, block-Frobenius QRCP
| Circuits | L=1 | L=2 | L=4 | L=8 | L=16 | L=32 |
|---|---:|---:|---:|---:|---:|---:|
| 250 | 1.57 | 2.30 | 2.86 | 3.43 | 5.12 | 8.55 |
| 500 | 1.08 | 1.43 | 1.73 | 2.04 | 3.00 | 4.75 |
| 1000 | 0.78 | 0.97 | 1.12 | 1.40 | 2.07 | 3.48 |
| 2000 | 0.46 | 0.63 | 0.75 | 1.00 | 1.58 | 2.63 |
| 3000 | 0.40 | 0.55 | 0.67 | 0.85 | 1.35 | 2.22 |
| 4000 | 0.37 | 0.52 | 0.62 | 0.76 | 1.14 | 1.98 |

## Mean held-out TVD (×10⁻³) by germ-power depth, replicate 0, random order (mean of two)
| Circuits | L=1 | L=2 | L=4 | L=8 | L=16 | L=32 |
|---|---:|---:|---:|---:|---:|---:|
| 250 | 2.64 | 3.31 | 3.66 | 4.98 | 7.92 | 13.22 |
| 500 | 1.39 | 1.90 | 2.25 | 3.02 | 4.71 | 7.98 |
| 1000 | 0.95 | 1.40 | 1.67 | 2.28 | 3.50 | 5.90 |
| 2000 | 0.63 | 0.95 | 1.21 | 1.63 | 2.56 | 4.25 |
| 3000 | 0.57 | 0.87 | 1.03 | 1.39 | 2.10 | 3.46 |
| 4000 | 0.55 | 0.78 | 0.92 | 1.22 | 1.87 | 3.15 |

## Mean held-out TVD (×10⁻³) by germ-power depth, replicate 0, shortest circuits
| Circuits | L=1 | L=2 | L=4 | L=8 | L=16 | L=32 |
|---|---:|---:|---:|---:|---:|---:|
| 250 | 8.37 | 10.75 | 14.92 | 21.43 | 37.47 | 53.35 |
| 500 | 5.38 | 6.11 | 8.11 | 11.88 | 21.67 | 36.79 |
| 1000 | 3.19 | 3.50 | 4.68 | 7.21 | 11.65 | 21.52 |
| 2000 | 2.01 | 2.62 | 3.14 | 4.91 | 8.25 | 14.87 |
| 3000 | 1.31 | 1.79 | 2.28 | 3.62 | 6.14 | 10.89 |
| 4000 | 0.97 | 1.30 | 1.74 | 2.60 | 4.21 | 7.62 |

## Held-out TVD of baselines that need no fit
| Replicate | ideal model | design-point model | sampled frequencies |
|---|---:|---:|---:|
| 0 | 0.1381 | 0.1249 | 0.0131 |
| 1 | 0.1302 | 0.1186 | 0.0127 |
