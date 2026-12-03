# Action-Free Learning for Data-Efficient Offline Goal-Conditioned RL

## Overview
This repo contains the implementation of [Action-Free Learning for Data-Efficient Offline Goal-Conditioned RL](https://openreview.net/forum?id=HIYwI8gykw). 


## Installation

This repository requires Python 3.10+ and is based on JAX. The main dependencies are
`jax >= 0.4.26` and `ogbench >= 1.1.3`.
To install the full dependencies, simply run:
```bash
pip install -r requirements.txt
```

# OGbench datasets

This paper uses the datasets provided in the OGbench task suite.
These datasets can be downloaded in [this website](https://rail.eecs.berkeley.edu/datasets/ogbench/) or it can be automatically downloaded by training a model with the `main.py` file.

## Reproducing paper results

We provide a complete list of command-line flags used to produce the paper results in [hyperparameters_pretrain.sh](/hyperparameters_pretrain.sh) and [hyperparameters_finetune.sh](/hyperparameters_finetune.sh). Aditionally, the [splits.sh](/splits.sh) script creates the dataset partitions used in the paper.
Here are some example commands:
```shell
# Full action-labeled dataset experiments
# QSIA on antsoccer-arena-navigate-v0 
python main.py --env_name=antsoccer-arena-navigate-v0 --agent=agents/qsia.py

# Action-limited experiments
# 1. Split 'antsoccer-arena-navigate-v0.npz' dataset
./splits
# 2. Pretrain QSIA on 'antsoccer-arena-navigate-v0-900k.npz' 
python main_pretrain.py --dataset_name=antsoccer-arena-navigate-v0-900k.npz --agent=agents/qsia.py --agent.pretrain=True

# 3. Finetune QSIA on 'antsoccer-arena-navigate-v0-100k.npz'
python main_finetune.py --env_name=antsoccer-arena-navigate-v0 --train_dataset=antsoccer-arena-navigate-v0-100k.npz --agent=agents/qsia.py --restore_path=... --restore_epoch=900000 
```

## Acknowledgments

This codebase is built on top of [horizon-reduction](https://github.com/seohongpark/horizon-reduction) and [OGBench](https://github.com/seohongpark/ogbench)'s reference implementations.
