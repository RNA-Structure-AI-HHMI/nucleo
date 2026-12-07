# RibonanzaNet inference wrapper

Command-line inference for RibonanzaNet-SS: one sequence in, the predicted secondary structure on stdout. Nucleo
uses `src/rnet_2d.py` for pseudoknot contacts (`scripts/conditioning/rnet_pk.py`). MIT licence (`LICENSE`).

## Setup

- `RibonanzaNet/` holds the files of the upstream RibonanzaNet code that inference imports (`Network.py`,
  `dropout.py`, `configs/pairwise.yaml`), with the upstream `LICENSE`, `README.md` and `env.yml` (MIT; not a
  submodule). The upstream training and submission scripts that `RibonanzaNet/README.md` describes are not included.
- `conda env create -f RibonanzaNet/env.yml -p .venv`, then `.venv/bin/pip install -r requirements.txt`. For
  `rnet_pk.py` the calling env is enough; it runs on CPU.
- The weights are not in the repository. They are in the author's public Kaggle dataset `shujun717/ribonanzanet-weights`
  (no login needed; 168 MB zip, four checkpoints). From `tools/rnet-inference/`, download and check the one this tool
  uses:

  ```bash
  mkdir -p RibonanzaNet-Weights && cd RibonanzaNet-Weights
  curl -L -o weights.zip https://www.kaggle.com/api/v1/datasets/download/shujun717/ribonanzanet-weights
  unzip -o weights.zip RibonanzaNet-SS.pt && rm weights.zip
  echo "626060952368affbf61b78b532d6166387094754b68bc0553da376f2d2b00d56  RibonanzaNet-SS.pt" | sha256sum -c
  ```

  Set `NUCLEO_RNET_WEIGHTS` to the folder that holds `RibonanzaNet-SS.pt` (the checksum is that of the published
  runs); without it the script reads `RibonanzaNet-Weights/` next to `src/`.

## Usage

```sh
.venv/bin/python src/rnet_2d.py GGGGAAAACCCC
```

It prints the secondary structure (dot-bracket) and its F1 confidence.
