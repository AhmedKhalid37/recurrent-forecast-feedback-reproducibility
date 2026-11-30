# Why N-HiTS and PatchTST, and what cannot be claimed

The final run independently tuned compact univariate implementations of N-HiTS (Challu et al., AAAI 2023) and PatchTST (Nie et al., ICLR 2023), with five candidate hyperparameter settings per task, five seeds and fixed forecast windows. They are **published, credible, strong reference architectures** for direct multi-horizon forecasting.

The reconstructed electricity benchmark is a 321-customer aggregate with a 100-to-100 forecast protocol. There is no public published leaderboard for this exact derived task. Consequently, neither N-HiTS nor PatchTST can truthfully be described as **the single strongest published method** on this task. Newer methods such as TimeMixer, iTransformer, and others may perform better, and direct approaches are not identical in optimization structure to recurrent free-running models.

If the instructor construes bonus tier 2 literally, ask whether *two independently tuned established published state-of-the-art-era baselines* satisfy the rubric, or run another current competitive model on the identical data using the same five-seed protocol. The latter is **not performed** in this package; no figures or metrics have been fabricated.

References:
- Challu et al. (2023). N-HiTS. https://doi.org/10.1609/aaai.v37i6.25854
- Nie et al. (2023). PatchTST. https://openreview.net/forum?id=Jbdc0vTOcol
- Brigato et al. (2025). There Are No Champions in Long-Term Time Series Forecasting. https://arxiv.org/abs/2502.14045
