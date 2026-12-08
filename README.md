# DroidbotX

[![Paper DOI](https://img.shields.io/badge/DOI-10.3390%2Fsym13020310-blue)](https://doi.org/10.3390/sym13020310)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

DroidbotX generates GUI test inputs for Android apps with Q-learning. It extends
[DroidBot](https://github.com/honeynet/droidbot) with an OpenAI Gym environment
(`droidbot/droidbot_env.py`) and a Q-learning exploration loop
(`droidbot/start_q_learning.py`). The agent learns which UI events lead to new
app states and uses that to steer exploration toward parts of the app it has not yet seen.
While it runs, DroidbotX builds a UI transition graph (UTG) that you can view in a browser.

The method and evaluation are described in the Symmetry 2021 paper (see [Citation](#citation)).
The code exactly as published is tagged
[`v1.0-symmetry2021`](https://github.com/husam88/DroidbotX/tree/v1.0-symmetry2021).

## Requirements

- Python **3.7** (TensorFlow 1.15 has no builds for Python 3.8 or newer). The original experiments used Python 3.6.
- Java
- Android SDK, with its `platform-tools` directory on your `PATH` (for `adb`)
- An Android emulator or a real device with USB debugging turned on

The reinforcement learning part uses Stable-Baselines 2 and TensorFlow 1.x. Both
are old, which is why the versions are pinned in `requirements.txt`.

## Installation

With conda (recommended):

```shell
git clone https://github.com/husam88/DroidbotX.git
cd DroidbotX
conda env create -f environment.yml
conda activate droidbotx
pip install -e .
```

With pip, inside a Python 3.7 virtual environment:

```shell
git clone https://github.com/husam88/DroidbotX.git
cd DroidbotX
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` is needed because DroidBot loads its HTML templates and
helper APKs from the installed package.

## Usage

1. Start an emulator, or connect a device and check that it shows up in `adb devices`.
2. Run the Q-learning script from the `droidbot` directory:

   ```shell
   cd droidbot
   python start_q_learning.py -a ../Benchmark/trikita.talalarmo_19.apk -o ../output/talalarmo -is_emulator -policy gym
   ```

   On a real device, leave out `-is_emulator`. If more than one device is
   connected, give the serial with `-d <device_serial>`.
3. Open `output/talalarmo/index.html` in a browser to see the UI transition graph.

Run `python start_q_learning.py -h` for all options (`-timeout`, `-grant_perm`, `-keep_app`, and others).

Notes on the run:

- The script runs 1000 Q-learning steps (`num_iterations` in `start_q_learning.py`).
- Every 10 steps it saves `q_function.npy`, `transition_function.npy` and
  `states.json` to the current working directory. The `fdroid/` folder holds an
  example of these files.
- When the steps are done, the script stops on purpose with a `ZeroDivisionError` (`1/0`).
  This is expected. The outputs saved up to that point are complete.

## Benchmark apps

`Benchmark/` contains APK files of the open-source apps used to evaluate DroidbotX.

## Repository layout

| Path | Contents |
| --- | --- |
| `droidbot/` | DroidBot source with the Gym environment (`droidbot_env.py`) and the Q-learning runner (`start_q_learning.py`) |
| `Benchmark/` | APKs of the apps used in the evaluation |
| `fdroid/` | Example Q-table, transition matrix and state map from a run |
| `script_samples/` | Example DroidBot input scripts (e.g. passing a login screen) |

## Citation

If you use DroidbotX, please cite:

> Yasin, H.N.; Hamid, S.H.A.; Raja Yusof, R.J. DroidbotX: Test Case Generation Tool for Android
> Applications Using Q-Learning. *Symmetry* **2021**, 13, 310. https://doi.org/10.3390/sym13020310

```bibtex
@article{yasin2021droidbotx,
  author  = {Yasin, Husam N. and Hamid, Siti Hafizah Ab and Raja Yusof, Raja Jamilah},
  title   = {DroidbotX: Test Case Generation Tool for Android Applications Using Q-Learning},
  journal = {Symmetry},
  volume  = {13},
  number  = {2},
  pages   = {310},
  year    = {2021},
  doi     = {10.3390/sym13020310}
}
```

GitHub's "Cite this repository" button (from `CITATION.cff`) gives the same reference.

## Credits and license

DroidbotX builds on [DroidBot](https://github.com/honeynet/droidbot) by Yuanchun Li and
contributors. Both are released under the MIT License; see [LICENSE](LICENSE).

## Status

This is research code kept for reproducibility and is not actively developed.
Issues are welcome, but replies may be slow.
