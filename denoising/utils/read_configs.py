import sys
from pathlib import Path

import os, yaml
import itertools
import numpy as np
import pandas as pd

try:
    from .getters import nested_get
except ImportError:
    from getters import nested_get

def nested_get(d, path):
    for p in path.split("."):
        d = d[p]
    return d

def get_configs(path: Path):
        configs = []
        for file in sorted(os.listdir(path)):
            if file.endswith(".yaml"):
                with open(os.path.join(path, file)) as f:
                    configs.append(yaml.safe_load(f))
        return configs

def get_experiment_configs(experiment_name: str, root="experiments"):
    """Merged model×data configs of an experiment.

    By default this is the full Cartesian product of model_configs/*.yaml and
    data_configs/*.yaml. If experiments/<name>/pairs.csv exists (columns
    model_config,data_config with file names), only the listed pairs are returned,
    e.g. for lead-specific PTB-XL models or models trained at different lengths.
    """
    import csv
    exp_dir = Path(root) / experiment_name

    def named(folder):
        return [(f, yaml.safe_load(open(folder / f)))
                for f in sorted(os.listdir(folder)) if f.endswith(".yaml")]

    pairs_file = exp_dir / "pairs.csv"
    wanted = None
    if pairs_file.exists():
        with open(pairs_file) as f:
            wanted = {(r["model_config"], r["data_config"]) for r in csv.DictReader(f)}

    configs = []
    for (mf, model_config), (df, data_config) in itertools.product(
            named(exp_dir / "model_configs"), named(exp_dir / "data_configs")):
        if wanted is None or (mf, df) in wanted:
            configs.append({**model_config, **data_config})
    return configs

def assemble_configs(data_configs: list[dict], model_configs: list[dict]):
        configs = []
        for data_config, model_config in itertools.product(data_configs, model_configs):
            config = {**model_config, **data_config}
            configs.append(config)
        return configs

def get_config_paths(configs, traits: list[str], experiment_name: str, output_folder: str = "outputs"):
        config_paths = []
        for config in configs:
            config_path_list = []
            for trait in traits:
                value = nested_get(config, trait)
                config_path_list.append(str(value))
            folder_name = "_".join(config_path_list)
            config_path = f'{output_folder}/{experiment_name}/{folder_name}/config.yaml'
            config_paths.append(config_path)
        return config_paths

# example usage of get config path
# read a config file
# with open('../configs/train_config.yaml') as f:
#     config = yaml.safe_load(f)

# fields = ['model.name', 'simulation_params.duration']
# experiment_name = 'template_experiment'
# config_path = get_config_paths([config], fields, experiment_name)[0]
# print(config_path)

# with open('../experiments/template2/experiment_config.yaml') as f:
#     config = yaml.safe_load(f)
