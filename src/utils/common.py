import yaml
import sys
from src.exception import CustomException

def read_yaml(path_to_yaml: str) -> dict:
    try:
        with open(path_to_yaml) as yaml_file:
            return yaml.safe_load(yaml_file)
    except Exception as e:
        raise CustomException(e, sys)