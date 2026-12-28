# Source and permission

E. Alpaydin & C. Kaynak (1998). [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49).
UCI Machine Learning Repository. [Dataset record and terms](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits).
Licensed under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
No endorsement implied. We redistribute two files unchanged. The software divides counts by 16,
learns weights and produces predictions and summaries. Keep this attribution with copies and exports.

[Source ZIP](https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip)
SHA-256 0d7b054fea010270e9b3f06411c654c5e59547732ad626381980baffe0a23fb0.
The SHA-256 of each extracted file is checked in src/data.mjs.

Each row has 64 block counts in raster order followed by the digit. Each count
sums a 4 by 4 block of a normalized 32 by 32 binary image. No names, original
forms or writer IDs are included here. UCI assigns 30 writers to training
(3,823 rows) and 13 different writers to test (1,797 rows). Within training
we stratify by class at the row level. The internal validation set may
share writers with the fitting set.
