# MambaIR x2 super-resolution: re-implementation and modifications

Re-run of a deep learning course project built on MambaIR (Guo et al., ECCV 2024, https://github.com/csguoh/MambaIR). Original code and license belong to the MambaIR authors.

## Results (x2, PSNR dB / SSIM, Y channel, 2-pixel border crop)

| Model | Params | Set5 | Set14 | B100 | Urban100 | Manga109 |
|---|---|---|---|---|---|---|
| Original MambaIR (retrained) | 20.42M | 38.2188/0.9613 | 33.9463/0.9207 | 32.3770/0.9020 | 33.0513/0.9360 | 39.4541/0.9788 |
| SC-MambaIR (light local branch) | 14.56M | 38.1960/0.9611 | 33.8515/0.9200 | 32.3507/0.9018 | 32.8941/0.9348 | 39.3437/0.9786 |
| MambaIR + Laplacian edge input | 20.43M | 38.1901/0.9612 | 33.9815/0.9210 | 32.3545/0.9018 | 33.0336/0.9358 | 39.4650/0.9788 |

## Training settings
- Data: DF2K (3,550 images), random 128x128 HR crops with flips and rotations, L1 loss, Adam, lr 2e-4
- Original and SC-MambaIR: 1 GPU, batch 2, 300k iterations, lr halved at 150k/240k/270k/285k, gradient checkpointing
- Edge model: batch 8, 100k iterations, lr halved at 50k/80k/90k/95k (not a strict like-for-like comparison)
- Paper setting for reference: 8 GPUs, batch 32, 500k iterations

## Methods
- SC-MambaIR (basicsr/archs/mambair_sc_arch.py): keeps SS2D; replaces CAB with depthwise 3x3, GELU, pointwise 1x1; learnable scales moved from the skip path onto the branches. 28.7% fewer parameters.
- Laplacian edge input (basicsr/archs/mambair_edge_arch.py): fixed Laplacian edge map through a zero-initialised 3x3 conv, added to the shallow features. Dropped idea.
- Fix in basicsr/archs/mambair_arch.py: the gradient checkpointing call now passes x_size, so the model trains in about 2 GB of GPU memory.

Configs: options/train/mine/
