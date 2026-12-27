🚀 [**HDF5 Data Collection and Cleaning Script Released!**](#data-collection-and-cleaning)

# EasyCarla-RL: A lightweight and beginner-friendly OpenAI Gym environment built on the CARLA simulator

## Overview

EasyCarla-RL provides a lightweight and easy-to-use Gym-compatible interface for the CARLA simulator, specifically tailored for reinforcement learning (RL) applications. It integrates essential observation components such as LiDAR scans, ego vehicle states, nearby vehicle information, and waypoints. The environment supports safety-aware learning with reward and cost signals, visualization of waypoints, and customizable parameters including traffic settings, number of vehicles, and sensor range. EasyCarla-RL is designed to help both researchers and beginners efficiently train and evaluate RL agents without heavy engineering overhead.

<div align="center">

<table>
  <tr>
    <td><img src="assets/part1.gif" width="100%"/></td>
    <td><img src="assets/part2.gif" width="100%"/></td>
    <td><img src="assets/part3.gif" width="100%"/></td>
  </tr>
</table>

</div>

## Installation

Clone the repository:

```bash
git clone https://github.com/silverwingsbot/EasyCarla-RL.git
cd EasyCarla-RL
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Install EasyCarla-RL as a local Python package:

```bash
pip install -e .
```

Make sure you have a running [CARLA simulator](https://carla.org/) server compatible with your environment.

For detailed installation instructions, please refer to the [official CARLA docs](https://carla.readthedocs.io/en/0.9.13/start_quickstart/)

## Quick Start

Run a simple demo to interact with the environment:

```bash
python easycarla_demo.py
```

This script demonstrates how to:
- Create and reset the environment
- Select random or autopilot actions
- Step through the environment and receive observations, rewards, costs, and done signals

Make sure your CARLA server is running before executing the demo.

## Data Collection and Cleaning

[collect_hdf5.py](collect_hdf5.py) records CARLA episodes, cleans the transitions, and checks the saved HDF5 file before you use it for training. Run the commands below from the repository root.

### Collect a dataset

If you already have EasyCarla installed, add the HDF5 dependency with `python -m pip install h5py==3.11.0`. For a new setup, follow [Installation](#installation). The collector was tested with Python 3.8, CARLA 0.9.13, and Gym 0.26.2.

> [!WARNING]
> Use a dedicated CARLA server. Collection reloads the map and clears vehicles, walkers, and sensors when resetting the environment. The default RPC port is `2000` on localhost. Traffic Manager uses port `8000`.

Start the server, then try two short episodes in Town03.

```bash
python collect_hdf5.py --episodes 2 --max-steps 100 --vehicles 8 --output demo.hdf5
```

| Output | Contents |
| --- | --- |
| `demo.hdf5` | **Use this file for training.** It contains the verified transitions in the [dataset format](#dataset-structure-hdf5) below. |
| `demo_raw.hdf5` | Original transitions, saved after each complete episode. Keep this file to resume collection. |
| `demo_report.json` | Collection settings, row counts, reasons for removal, and sample indices of removed rows and added boundaries. |

For a longer run, choose a fresh output name. The following example uses 100 background vehicles and a limit of 1,000 steps per episode, both defaults.

```bash
python collect_hdf5.py --episodes 100 --policy mixed --expert-ratio 0.8 --output train.hdf5
```

| `--policy` | How the collector chooses each action |
| --- | --- |
| `mixed` (default) | Use Traffic Manager with probability `--expert-ratio` (default 0.8), otherwise sample a random action. |
| `expert` | Let CARLA Traffic Manager drive the ego vehicle. |
| `random` | Independently sample throttle in [0, 1], steering in [−0.6, 0.6], and brake in [0, 0.3]. |
| `legacy-mixed` | Choose expert control (40%), constant throttle with sinusoidal steering (30%), or random control (30%). |

Use `--expert-first N` to start with N expert episodes before switching to the selected policy. The collector records the applied control and the actual next observation, including the last step. The seed controls Python and NumPy sampling. CARLA runs can still differ. Run `python collect_hdf5.py --help` for all options.

### Resume collection

Repeat the command with `--resume` and the same settings and output path. You can increase `--episodes` to set a new **total**. This example extends the 100-episode run to 150 episodes.

```bash
python collect_hdf5.py --episodes 150 --policy mixed --expert-ratio 0.8 --output train.hdf5 --resume
```

The script resumes from the last complete episode in `train_raw.hdf5` and refreshes the training file and report for that run. Without `--resume`, choose a new output path to avoid overwriting existing files.

### Clean or check an existing file

These commands run offline with NumPy and h5py. They do not start CARLA. The example uses the [downloadable dataset](#-download-dataset) as input and writes a separate training file.

```bash
python -m pip install numpy h5py
python collect_hdf5.py --clean-only easycarla_offline_dataset.hdf5 --output cleaned.hdf5
python collect_hdf5.py --check cleaned.hdf5
```

The cleaner checks all eight datasets and removes rows with NaN or infinity, invalid binary flags, out-of-range actions, or an entirely zero current or next observation. It keeps valid zero actions, rewards, costs, and padding.

At a gap, the cleaner sets `done=True` on the last valid transition before the break and preserves its recorded next observation. This prevents unrelated trajectories from being joined. Treat `done` as a segment boundary that can also indicate a time limit or a data cutoff.

`--check` is read-only and returns a nonzero exit code if validation fails. The original download has two missing episode boundaries. Cleaning that file restores both flags and retains all 1,114,451 transitions.

## Advanced Example: Evaluation with Diffusion Q-Learning

For a more advanced usage, you can run a pre-trained [Diffusion Q-Learning](https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL) agent in the EasyCarla-RL environment:

```bash
cd example
python run_dql_in_carla.py
```

Make sure you have downloaded or prepared a trained model checkpoint under the `example/params_dql/` directory.

This example demonstrates:
- Loading a pre-trained RL agent
- Interacting with EasyCarla-RL for evaluation
- Evaluating the performance of a real RL model on a simulated autonomous driving task

## 📥 Download Dataset

This repository provides an offline dataset for training and evaluating RL agents in the EasyCarla-RL environment.

This dataset includes over **7,000 trajectories** and **1.1 million timesteps**, collected from a mix of expert and random policies (with an **8:2 ratio** of expert to random), recorded in the Town03 map. The data is stored in **HDF5 format**.

You can download it from either of the following sources:

*  [Download from Hugging Face (direct link)](https://huggingface.co/datasets/silverwingsbot/easycarla/resolve/main/easycarla_offline_dataset.hdf5)
*  [Download from 百度网盘 (提取码: 2049)](https://pan.baidu.com/s/1yhCFzl4RFHzxfszebYnOIg?pwd=2049)

Filename: `easycarla_offline_dataset.hdf5` Size: \~2.76 GB Format: HDF5

### Dataset Structure (HDF5)

Each sample in the dataset includes the following fields:

```
/                         (root)
├── observations          → shape: [N, 307]        # concatenated: ego_state + lane_info + lidar + nearby_vehicles + waypoints
├── actions               → shape: [N, 3]          # [throttle, steer, brake]
├── rewards               → shape: [N]             # scalar reward per step
├── costs                 → shape: [N]             # safety-related cost signal per step
├── done                  → shape: [N]             # 1 if episode ends
├── next_observations     → shape: [N, 307]        # next-step observations, same format as observations
├── info                  → dict containing:
│   ├── is_collision      → shape: [N]             # 1 if collision occurs
│   └── is_off_road       → shape: [N]             # 1 if vehicle leaves the road
```

* `N` is the number of total timesteps across all episodes (\~1.1 million).
* `observations` and `next_observations` are 307-dimensional vectors formed by concatenating:

  * `ego_state` (9) + `lane_info` (2) + `lidar` (240) + `nearby_vehicles` (20) + `waypoints` (36)

### Observation Format

Each observation in the dataset is stored as a **307-dimensional flat vector**, constructed by concatenating several components in the following order:

```python
# Flattening function used during data generation

def flatten_obs(obs_dict):
    return np.concatenate([
        obs_dict['ego_state'],        # 9 dimensions
        obs_dict['lane_info'],        # 2 dimensions
        obs_dict['lidar'],            # 240 dimensions
        obs_dict['nearby_vehicles'],  # 20 dimensions
        obs_dict['waypoints']         # 36 dimensions
    ]).astype(np.float32)  # Total: 307 dimensions
```

This format allows for efficient training of neural networks while preserving critical spatial and semantic information.

### How to Load and Train with HDF5 Dataset？

This example shows how to load the offline dataset and use it in a typical RL training loop. The model here is a placeholder — you can plug in any behavior cloning, Q-learning, or actor-critic model.

```python
import h5py
import torch
import numpy as np

# === Load dataset from HDF5 ===
with h5py.File('easycarla_offline_dataset.hdf5', 'r') as f:
    observations = torch.tensor(f['observations'][:], dtype=torch.float32)
    actions = torch.tensor(f['actions'][:], dtype=torch.float32)
    rewards = torch.tensor(f['rewards'][:], dtype=torch.float32)
    next_observations = torch.tensor(f['next_observations'][:], dtype=torch.float32)
    dones = torch.tensor(f['done'][:], dtype=torch.float32)

# === (Optional) check shape info ===
print("observations:", observations.shape)
print("actions:", actions.shape)

# === Placeholder model example ===
class YourModel(torch.nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()
        # define your model here
        pass

    def forward(self, obs):
        # define forward pass
        return None

# === Training setup ===
model = YourModel(obs_dim=observations.shape[1], act_dim=actions.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
loss_fn = torch.nn.MSELoss()

# === Offline RL training loop ===
for epoch in range(1, 11):  # e.g. 10 epochs
    for step in range(100):  # e.g. 100 steps per epoch
        # sample random batch
        idx = np.random.randint(0, len(observations), size=256)
        obs_batch = observations[idx]
        act_batch = actions[idx]
        rew_batch = rewards[idx]
        next_obs_batch = next_observations[idx]
        done_batch = dones[idx]

        # forward, compute loss
        pred = model(obs_batch)  # e.g. predict action or Q-value
        loss = loss_fn(pred, act_batch)  # just an example

        # backward and update
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"[Epoch {epoch}] Loss: {loss.item():.4f}  # Replace with your own logging or evaluation")
```

## Project Structure

```
EasyCarla-RL/                    
├── easycarla/                 # Main environment module (Python package)
│   ├── envs/                     
│   │   ├── __init__.py           
│   │   └── carla_env.py       # Carla environment wrapper following the Gym API
│   └── __init__.py               
├── example/                   # Advanced example
│   ├── agents/                   
│   ├── params_dql/               
│   ├── utils/                    
│   └── run_dql_in_carla.py    # Script to run a pretrained RL model
├── easycarla_demo.py          # Quick Start demo script (basic Gym-style environment interaction)
├── collect_hdf5.py            # Collect, clean, and validate offline RL datasets
├── requirements.txt              
├── setup.py                      
└── README.md                     
```

## License

This project is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).

## Author

Created by [SilverWings](https://github.com/silverwingsbot)

## 💓 Acknowledgement

This project is made possible thanks to the following outstanding open-source contributions:

- [CARLA](https://github.com/carla-simulator/carla)
- [gym-carla](https://github.com/cjy1992/gym-carla)
- [Diffusion Q-Learning](https://github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL)
