import os 
import yaml 


def set_nested(cfg: dict, dotted_key: str, value):
    """Set cfg["a"]["b"]["c"] = value, given dotted_key "a.b.c"."""
    keys = dotted_key.split(".")
    node = cfg
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value

def load_yaml(path):
    
    with open(path, "r", encoding="utf-8") as file:
    
        data = yaml.safe_load(file)

    return data or {}

