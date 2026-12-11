
# Conditional VAE Design

Primary objective:
Generate synthetic indoor RF measurements under limited supervision
and evaluate whether they improve Graph-XGB CQI prediction.

Variant A: Raw RF cVAE

Generated variables:
- RSSI
- RSRP
- RSRQ
- SNR
- CQI

Conditioning inputs:
- latitude
- longitude
- altitude
- UL
- DL
- distance to core
- floor number

Architecture:
- Encoder: 12 -> 64 -> 32
- Latent dimension: 8
- Decoder: 15 -> 32 -> 64 -> 5

Loss:
- MSE reconstruction loss
- KL divergence
- beta = 1.0

CQI:
- continuous during training
- rounded and clipped to [0, 15] during generation

Variant B:
10-dimensional PCA representation from Graph-XGB GNN embeddings.
