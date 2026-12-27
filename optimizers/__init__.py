"""The five black-box optimizers of the benchmark: GA, PSO, DE, GWO and BO.

Each optimizer is one module (GA.py, ...) with its settings in <NAME>_config.py. main.py imports them as
optimizers.<NAME>; one can also be run alone from the repository root, e.g. `python -m optimizers.PSO`.
"""
