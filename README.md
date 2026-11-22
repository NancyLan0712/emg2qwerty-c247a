# C147/247 Final Project
### Fall 2026

This course project is built upon the emg2qwerty work from Meta. The first section of this README provides some guidance for working with the repo and contains a running list of FAQs. **Note that the rest of the README is from the original repo and we encourage you to take a look at their work.**

## Guiding Tips + FAQs
_Last updated 2/13/2025_
- Read through the Project Guidelines to ensure that you have a clear understanding of what we expect
- Familiarize yourself with the prediction task and get a high-level understanding of their base architecture (it would be beneficial to read about CTC loss)
- Get comfortable with the codebase
  - ```lightning.py``` + ```modules.py``` - where most of your model architecture development will take place
  - ```data.py``` - defines PyTorch dataset (likely will not need to touch this much)
  - ```transforms.py``` - implement more data transforms and other preprocessing techniques
  - ```config/*.yaml``` - modify model hyperparameters and PyTorch Lightning training configuration
    - **Q: How do we update these configuration files?** A: Note the structure of YAML files include basic key-value pairs (i.e. ```<key>: <value>```) and hierarchical structure. So, for instance, if we wanted to update the ```mlp_features``` hyperparameter of the ```TDSConvCTCModule```, we would change the value at line 5 of ```config/model/tds_conv_ctc.yaml``` (under ```module```). _Read more details [here](https://pytorch-lightning.readthedocs.io/en/1.3.8/common/lightning_cli.html)._
    - **Q: Where do we configure data splitting?** A: Refer to ```config/user/single_user.yaml```. Be careful with your edits, so that you don't accidentally move the test data into your training set.

## Team workflow

### Reproducing the baseline (A0)

1. **Data.** Download subject `89335547` from the course Box link. Put its 18 `.hdf5`
   files **directly** in `data/` (`data/<session>.hdf5`, not `data/89335547/...`):
   `emg2qwerty/train.py` looks them up there. The zip has a `89335547/` folder inside,
   so move the files out of it. Check with `ls data/*.hdf5 | wc -l` → `18` (16 train,
   1 val, 1 test, as listed in `config/user/single_user.yaml`). `data` and `logs/` are
   git-ignored.
2. **Environment.** ⚠️ **Python 3.10 is required**: the pinned versions in
   `requirements.txt` (`numpy==1.26.4`, `torch==2.3.0`, `pandas`, `scipy`, `trio`,
   kenlm) only install cleanly on 3.10. On a newer Python (e.g. Colab), see the
   workarounds below.
   ```shell
   pip install -r requirements.txt
   pip install -e .
   python -c "import torch; print(torch.cuda.is_available())"   # True
   ```
   `requirements.txt` builds `kenlm` from source, and `emg2qwerty/decoder.py` imports it
   even for greedy decoding, so it can't be skipped. If it fails with
   `CMAKE_CXX_COMPILER not set`, install a compiler first (Ubuntu/WSL):
   `sudo apt install -y build-essential zlib1g-dev libbz2-dev liblzma-dev libboost-program-options-dev libboost-system-dev libboost-thread-dev libboost-test-dev`.
   With CMake 4, kenlm's build also needs `export CMAKE_POLICY_VERSION_MINIMUM=3.5`
   (CMake 4 refuses its old `cmake_minimum_required`).

   **On Colab** (Python 3.13, newer torch and NumPy), these workarounds were needed
   (reported in #20):
   - The `pandas` / `scipy` pins have no Python 3.13 wheels: skip them and keep the
     versions Colab ships.
   - `trio==0.23.2` crashes on Python 3.13: `pip install -U trio`.
   - kenlm's pre-generated `kenlm.cpp` doesn't compile on Python 3.13: regenerate it with
     Cython 3 (`cython -3 --cplus python/kenlm.pyx` in the kenlm checkout) before
     `pip install`.
   - pytorch-lightning 1.8.6 uses `np.Inf`, removed in NumPy 2: `pip install "numpy<2"`.
   - torch ≥ 2.6 loads checkpoints with `weights_only=True` by default, which breaks
     `load_from_checkpoint` (also in `scripts/evaluate.py`): set
     `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` (`%env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in a
     notebook).

   Note the Python / torch versions with your runs: results on Colab's stack and on the
   pinned Python 3.10 one aren't guaranteed to be identical.
3. **Smoke test** (1 epoch; should finish and write `logs/<date>/<time>_smoke/checkpoints/`):
   ```shell
   python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=1 exp_id=smoke
   ```
   Its CER stays near 100%: that's expected. The LR warms up over 10 epochs
   (`warmup_epochs: 10`), so after 1 epoch the model has barely trained.
4. **Full baseline** (40 epochs; `config/base.yaml` defaults to 150). Run it in `tmux`
   on a VM so it survives a disconnect:
   ```shell
   python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=40 exp_id=A0
   ```
   Every run takes an `exp_id` (`A0`, `A1-bilstm`, ...). It names the run folder
   `logs/<date>/<time>_<exp_id>/` and its row in `results/runs.csv`.

   Expected: best val CER **22.62%** at epoch 39 (greedy decoding; the handout says
   ~30%), 5.29M parameters, ~28 s per epoch on an RTX 3070 Ti Laptop GPU (~20 min for
   40 epochs). Our A0 row is in `results/runs.csv`.

   ⚠️ After training, `train.py` also evaluates the test split and prints test metrics.
   Don't record or look at them: the test set is used once, at the end (#14).

### Evaluating a run and logging results

```shell
python scripts/evaluate.py --ckpt logs/<date>/<time>_<exp_id>/checkpoints/<best>.ckpt
```

- **Pass the `epoch=…-step=….ckpt` file, not `last.ckpt`.** `checkpoints/` holds both:
  `epoch=…` is the checkpoint with the best `val/CER`, and `last.ckpt` is the final
  epoch (`save_last: True`). `best_val_cer` in `runs.csv` is the CER of whichever
  checkpoint you pass.
- **Evaluating on a different machine from the one you trained on?** Pass
  `--hardware "<training GPU>"` (e.g. `--hardware "NVIDIA Tesla T4"`). Otherwise the
  `hardware` column records the evaluating machine's GPU, and `sec_per_epoch` gets
  compared against the wrong one.
- **`runs.csv` is shared, so commit your rows soon after a run** to keep merge conflicts
  rare. On a conflict, keep both sides' rows.

It reads the run's own config, so it works for any model trained with
`emg2qwerty.train`, and on the val split it uses the same windows as validation during
training, so its CER equals the logged `val/CER`. It prints:

- CER with substitutions / deletions / insertions, as counts, as % of target characters
  and as a share of all errors
- CER per hand (`left` / `right` / `other`)
- the top-10 confused pairs and the most-deleted characters

It saves `results/preds/<exp_id>_val.json` (per-session predictions and targets) and
`results/figs/<exp_id>_val_confusion.png`, and adds or updates the run's row in
`results/runs.csv` (`exp_id, description, config_overrides, seed, n_params, epochs,
sec_per_epoch, best_val_cer, test_cer, ckpt_path, hardware, owner, date`). Use
`--description "..."` for the row's description and `--decoder ctc_beam` to compare
decoders (that doesn't touch `runs.csv`). In your own code, use
`emg2qwerty.runs_log.log_run(exp_id, ...)`; don't edit the CSV by hand. `test_cer` stays
empty until #14; `--split test` refuses to run without `--final-test`.

`sec_per_epoch` (training + validation) comes from the run's TensorBoard events and is
only comparable between runs on the same GPU, hence the `hardware` column. Curves:
`tensorboard --logdir logs` (on a VM, forward the port:
`gcloud compute ssh VM_NAME -- -L 6006:localhost:6006`).

**Error types** are from the model's point of view: a *deletion* is a target character
missing from the prediction, an *insertion* an extra predicted character. ⚠️ The
`val/IER` and `val/DER` logged during training are the other way round
(`emg2qwerty/metrics.py` aligns `editops(prediction, target)`, so its "insertions" are
characters the model missed). The total CER is the same; for the report, use the
numbers from `scripts/evaluate.py`.

**Hand map** (`emg2qwerty/hand_map.py`, the one definition everyone uses): each
character goes to the hand that presses its key in QWERTY touch typing, and shifted
symbols go with their base key. This differs from #3's first sketch ("right = ... +
punctuation"): `` ` ~ ! @ # $ % `` are typed with the left hand, so they count as
`left`, and enter (⏎) joins space, backspace and shift in `other`. Use this definition
in the report.

| group | keys |
|---|---|
| `left` | `` ` 1 2 3 4 5 q w e r t a s d f g z x c v b `` and their shifted forms (`~ ! @ # $ %`, capitals) |
| `right` | `6 7 8 9 0 - = y u i o p [ ] \ h j k l ; ' n m , . /` and their shifted forms |
| `other` | space, backspace, enter, shift |

Substitutions and deletions count toward the hand of the target character; insertions
toward the hand of the predicted character. A group's CER is its errors over its number
of target characters.

# emg2qwerty
[ [`Paper`](https://arxiv.org/abs/2410.20081) ] [ [`Dataset`](https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz) ] [ [`Blog`](https://ai.meta.com/blog/open-sourcing-surface-electromyography-datasets-neurips-2024/) ] [ [`BibTeX`](#citing-emg2qwerty) ]

A dataset of surface electromyography (sEMG) recordings while touch typing on a QWERTY keyboard with ground-truth, benchmarks and baselines.

<p align="center">
  <img src="https://github.com/user-attachments/assets/71a9f361-7685-4188-83c3-099a009b6b81" height="80%" width="80%" alt="alt="sEMG recording" >
</p>

## Setup

```shell
# Install [git-lfs](https://git-lfs.github.com/) (for pretrained checkpoints)
git lfs install

# Clone the repo, setup environment, and install local package
git clone git@github.com:joe-lin-tech/emg2qwerty.git ~/emg2qwerty
cd ~/emg2qwerty
conda env create -f environment.yml
conda activate emg2qwerty
pip install -e .

# Download the dataset, extract, and symlink to ~/emg2qwerty/data
cd ~ && wget https://fb-ctrl-oss.s3.amazonaws.com/emg2qwerty/emg2qwerty-data-2021-08.tar.gz
tar -xvzf emg2qwerty-data-2021-08.tar.gz
ln -s ~/emg2qwerty-data-2021-08 ~/emg2qwerty/data
```

## Data

The dataset consists of 1,136 files in total - 1,135 session files spanning 108 users and 346 hours of recording, and one `metadata.csv` file. Each session file is in a simple HDF5 format and includes the left and right sEMG signal data, prompted text, keylogger ground-truth, and their corresponding timestamps. `emg2qwerty.data.EMGSessionData` offers a programmatic read-only interface into the HDF5 session files.

To load the `metadata.csv` file and print dataset statistics,

```shell
python scripts/print_dataset_stats.py
```

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012947-66cab4c4-963c-4f1a-af12-47fea1681f09.png" alt="Dataset statistics" height="50%" width="50%">
</p>

To re-generate data splits,

```shell
python scripts/generate_splits.py
```

The following figure visualizes the dataset splits for training, validation and testing of generic and personalized user models. Refer to the paper for details of the benchmark setup and data splits.

<p align="center">
  <img src="https://user-images.githubusercontent.com/172884/131012465-504eccbf-8eac-4432-b8aa-0e453ad85b49.png" alt="Data splits">
</p>

To re-format data in [EEG BIDS format](https://bids-specification.readthedocs.io/en/stable/04-modality-specific-files/03-electroencephalography.html),

```shell
python scripts/convert_to_bids.py
```

## Training

Generic user model:

```shell
python -m emg2qwerty.train \
  user=generic \
  trainer.accelerator=gpu trainer.devices=8 \
  --multirun
```

Personalized user models:

```shell
python -m emg2qwerty.train \
  user="single_user" \
  trainer.accelerator=gpu trainer.devices=1
```

If you are using a Slurm cluster, include "cluster=slurm" override in the argument list of above commands to pick up `config/cluster/slurm.yaml`. This overrides the Hydra Launcher to use [Submitit plugin](https://hydra.cc/docs/plugins/submitit_launcher). Refer to Hydra documentation for the list of available launcher plugins if you are not using a Slurm cluster.

## Testing

Greedy decoding:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_greedy \
  hydra.launcher.mem_gb=64 \
  --multirun
```

Beam-search decoding with 6-gram character-level language model:

```shell
python -m emg2qwerty.train \
  user="glob(user*)" \
  checkpoint="${HOME}/emg2qwerty/models/personalized-finetuned/\${user}.ckpt" \
  train=False trainer.accelerator=cpu \
  decoder=ctc_beam \
  hydra.launcher.mem_gb=64 \
  --multirun
```

The 6-gram character-level language model, used by the first-pass beam-search decoder above, is generated from [WikiText-103 raw dataset](https://huggingface.co/datasets/wikitext), and built using [KenLM](https://github.com/kpu/kenlm). The LM is available under `models/lm/`, both in the binary format, and the human-readable [ARPA format](https://cmusphinx.github.io/wiki/arpaformat/). These can be regenerated as follows:

1. Build kenlm from source: <https://github.com/kpu/kenlm#compiling>
2. Run `./scripts/lm/build_char_lm.sh <ngram_order>`

## License

emg2qwerty is CC-BY-NC-4.0 licensed, as found in the LICENSE file.

## Citing emg2qwerty

```
@misc{sivakumar2024emg2qwertylargedatasetbaselines,
      title={emg2qwerty: A Large Dataset with Baselines for Touch Typing using Surface Electromyography},
      author={Viswanath Sivakumar and Jeffrey Seely and Alan Du and Sean R Bittner and Adam Berenzweig and Anuoluwapo Bolarinwa and Alexandre Gramfort and Michael I Mandel},
      year={2024},
      eprint={2410.20081},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2410.20081},
}
```
