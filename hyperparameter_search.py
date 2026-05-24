# Lightweight experiment launcher. It intentionally calls test_train.py rather than
# duplicating training logic.
import itertools
import subprocess

configs = {
    'model': ['mlp'],
    'optimizer': ['sgd', 'momentum'],
    'lr': [0.06, 0.03],
    'dropout': [0.0, 0.2],
}

for values in itertools.product(*configs.values()):
    cfg = dict(zip(configs.keys(), values))
    cmd = ['python', 'codes/test_train.py', '--epochs', '3']
    for k, v in cfg.items():
        cmd += [f'--{k}', str(v)]
    print('Running:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
