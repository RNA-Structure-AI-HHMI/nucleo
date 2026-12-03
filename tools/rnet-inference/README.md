# RibonanzaNet inference wrapper

Command-line inference for RibonanzaNet-SS: one sequence in, the predicted secondary structure on stdout. Nucleo
uses `src/rnet_2d.py` for pseudoknot contacts (`scripts/conditioning/rnet_pk.py`). MIT licence (`LICENSE`).

## Setup

- `RibonanzaNet/` holds the files of the upstream RibonanzaNet code that inference imports (`Network.py`,
  `dropout.py`, `configs/pairwise.yaml`), with the upstream `LICENSE`, `README.md` and `env.yml` (MIT; not a
  submodule). The upstream training and submission scripts that `RibonanzaNet/README.md` describes are not included.
- `conda env create -f RibonanzaNet/env.yml -p .venv`, then `.venv/bin/pip install -r requirements.txt`. For
  `rnet_pk.py` the calling env is enough; it runs on CPU.
- The weights are not in the repository. Download the pretrained RibonanzaNet-SS checkpoint (the example notebooks
  in `RibonanzaNet/README.md` load it) and set `NUCLEO_RNET_WEIGHTS` to the folder that holds `RibonanzaNet-SS.pt`;
  without it the script reads `RibonanzaNet-Weights/` next to `src/`.

## Usage

```sh
.venv/bin/python src/rnet_2d.py GGGGAAAACCCC
```

It prints the secondary structure (dot-bracket) and its F1 confidence.
