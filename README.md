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
   python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 trainer.max_epochs=1 test=False exp_id=smoke
   ```
   Its CER is meaningless, and can be far above 100% (1358% in the #41 fresh-clone
   test): the untrained model emits many extra characters. That's expected. The LR warms
   up over 10 epochs (`warmup_epochs: 10`), so after 1 epoch the model has barely trained.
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

## Reproducing the report

Every result in the report comes from `results/runs.csv` and the files next to it in
`results/`. This section gives the command behind each one. The `config_overrides`
column of `runs.csv` and `hydra_configs/overrides.yaml` in each run folder record the
exact overrides of every run.

### Training (Exps A–D)

Every training run is the baseline command with a different `exp_id` and extra
overrides:

```shell
python -m emg2qwerty.train user=single_user trainer.accelerator=gpu trainer.devices=1 \
  trainer.max_epochs=40 test=False exp_id=<exp_id> <overrides>
```

`test=False` stops `train.py` from evaluating the test split at the end (#14).
`trainer.accelerator=gpu trainer.devices=1` is also the default in `config/base.yaml`.

| Exp | `exp_id` | `<overrides>` |
|---|---|---|
| A0 TDS | `A0` | (none) |
| A0 TDS on a T4 (timing) | `A0-t4` | (none) |
| A1 BiLSTM | `A1-bilstm` | `model=lstm optimizer.lr=1e-3` |
| A1 LSTM (uni.) | `A1u-lstm` | `model=lstm module.bidirectional=false module.hidden_size=440 optimizer.lr=1e-3` |
| A1 LR sweep (20 epochs) | `A1-lr1e-3`, `A1-lr3e-4`, `A1-lr1e-4` | `model=lstm optimizer.lr=<lr> trainer.max_epochs=20` |
| A2 BiGRU | `A2-bigru` | `model=gru optimizer.lr=1e-3` |
| A3 TDS+BiLSTM | `A3-tds-lstm` | `model=tds_lstm` |
| A4 Transformer | `A4-transformer` | `model=transformer optimizer.lr=3e-4` |
| A4 Transformer, 6 layers | `A4-6L` | `model=transformer module.encoder.num_layers=6 optimizer.lr=3e-4` |
| A4 Transformer, ALiBi | `A4-alibi` | `model=transformer module.encoder.pos_encoding=alibi optimizer.lr=3e-4` |
| A5 Conformer | `A5-conformer` | `model=conformer optimizer.lr=3e-4` |
| B electrodes, TDS | `B-tds-ch8`, `B-tds-ch4`, `B-tds-ch2` | `channels=[0,2,4,6,8,10,12,14]`, `channels=[0,4,8,12]`, `channels=[0,8]` |
| B electrodes, Conformer | `B-best-ch16`, `B-best-ch8`, `B-best-ch4`, `B-best-ch2` | `model=conformer optimizer.lr=3e-4`, plus the same `channels=` |
| B one hand | `B-tds-left`; `B-best-left`, `B-best-right` | `hands=[left]`; `model=conformer optimizer.lr=3e-4 hands=[left]` / `[right]` |
| B channel dropout | `B-tds-dropout`, `B-tds-dropout-r0.125` | `channel_dropout.p=0.5 channel_dropout.rate=0.5` / `0.125` |
| C sampling rate, TDS | `C-2000`, `C-1000`, `C-500`, `C-250`, `C-125` | `sampling_rate=<Hz>` (none for 2000) |
| C naive decimation | `C-500-naive` | `sampling_rate=500 resample.naive=true` |
| C sampling rate, Conformer | `C-conf-<Hz>`, `C-conf-500-naive` | `model=conformer optimizer.lr=3e-4 sampling_rate=<Hz>` (plus `resample.naive=true`) |
| C channels × rate (TDS) | `C-ch8-500`, `C-ch8-250`, `C-ch4-500`, `C-ch4-250` | `channels=[...] sampling_rate=<Hz>`, channels as in Exp B |
| D augmentation (Conformer) | `D0` (none) | `model=conformer optimizer.lr=3e-4 band_rotation.transform.offsets=[0] temporal_jitter.max_offset=0 specaug.n_time_masks=0 specaug.n_freq_masks=0` |
| | `D1` (default) | is `A5-conformer` |
| | `D2` (no band rotation) | `model=conformer optimizer.lr=3e-4 band_rotation.transform.offsets=[0]` |
| | `D3` (no SpecAugment) | `model=conformer optimizer.lr=3e-4 specaug.n_time_masks=0 specaug.n_freq_masks=0` |
| | `D4`, `D5`, `D6` | `model=conformer optimizer.lr=3e-4` plus `channel_gain.p=1.0`, `gaussian_noise.p=1.0`, `time_stretch.p=1.0` |

**Seeds.** A run without a suffix uses the default `seed: 1501`. The extra seeds add
`seed=<seed>` and the suffix `-s<seed>` to the `exp_id`, e.g.
`seed=1502 exp_id=A5-conformer-s1502 model=conformer optimizer.lr=3e-4`. Table 1's
models (A0, A1-bilstm, A3-tds-lstm, A5-conformer), `B-tds-ch2` and `B-best-ch2` have
seeds 1501–1503.

### Evaluation and analysis

- **Val CER and S/D/I:** `python scripts/evaluate.py --ckpt <run>/checkpoints/<best>.ckpt`
  (see above). Beam search adds `--decoder ctc_beam`, which uses the 6-gram character LM
  committed in `models/lm/` (`scripts/lm/build_char_lm.sh` rebuilds it).
- **Train CER without augmentation (Table 2):** the same with `--split train`.
- **Electrode importance and dead electrodes (Exp B):**
  `python scripts/channel_importance.py --ckpt <ckpt>`, for `A0`, `B-best-ch16` and
  `B-tds-dropout-r0.125`. Writes `results/channel_importance/<exp_id>.json`.
- **Frequency-band ablation (Exp C):** `python scripts/band_ablation.py --ckpt <ckpt>`,
  for `C-2000`, `C-1000`, `C-500` and `C-conf-1000`. Writes
  `results/tables/band_ablation_<exp_id>.csv`.

### The test run (#14)

The test set was evaluated once, on 2026-12-02, for the 53 checkpoints frozen with
`scripts/freeze_checkpoints.py` (#49). **Don't run it again.** For the record:

```shell
TEST_MODE=whole DECODERS="ctc_greedy ctc_beam" scripts/run_test.sh --final-test <Table 1 exp_ids>
TEST_MODE=whole DECODERS=ctc_greedy scripts/run_test.sh --final-test <the other exp_ids>
```

It filled `runs.csv`'s `test_cer_greedy` / `test_cer_beam` and saved
`results/preds/<exp_id>_test_ctc_<decoder>.json` and the confusion matrices.
`scripts/run_test.sh --dry-run` runs the same pipeline on val without logging anything.

### Figures and tables

```shell
python scripts/make_figures.py        # Table 1, Fig 1-4, Table 2, test_errors.csv
python scripts/make_table2.py         # Table 2 (Exp D) as CSV / Markdown
```

`make_figures.py` reads only committed files, so it runs without data or checkpoints.
`--export-curves` first rewrites `results/curves/<exp_id>.csv` from this machine's
TensorBoard logs.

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
