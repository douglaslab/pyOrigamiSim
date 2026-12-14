# Bundled Unified UC3B Fast-Mode Weights

These three compact PyTorch checkpoints (~3.5 MB total) power default `--mode auto` (`nUC3B`) in `origamisim.py`:

| File | Architecture | Parameters | Role |
|---|---|---:|---|
| `uc3b_surrogate_best.pt` | E(3) 4-layer GNN + SE(3) 102-coeff body-quartic head | 378,347 (inference) / 457,069 (total) | Single-domain & pre-folded bundle deformation (Route D) |
| `rb_poser_v2.pt` | Evoformer-style body-distance graph transformer | 236,081 | Multi-domain 3D inter-body distogram prediction |
| `rbflownet.pt` | 48-step SE(3)-equivariant unrolled Gauss–Newton flow | 196,228 | Multi-domain rigid-body pose refinement |

Training-free `--mode geometric` (`gUC3B`) requires no neural weights. See `SHA256SUMS.txt` for checksums.
