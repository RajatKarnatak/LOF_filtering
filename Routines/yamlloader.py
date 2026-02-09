import argparse
import yaml
import os
import sys
from glob import glob

def load_config():
    # Argument parser for custom command-line options
    parser = argparse.ArgumentParser(description="Run Streamlit app with YAML configuration files.")
    parser.add_argument('--config-dir', type=str, help="Path to the directory containing YAML configuration files", required=True)
    args = parser.parse_args()

    config_dir = args.config_dir

    # Verify the configuration directory path
    if not os.path.isdir(config_dir):
        print(f"Invalid configuration directory: {config_dir}")
        sys.exit(1)

    # Find all YAML files in the directory
    yaml_files = glob(os.path.join(config_dir, '*.yaml')) + glob(os.path.join(config_dir, '*.yml'))

    if not yaml_files:
        print(f"No YAML files found in the directory: {config_dir}")
        sys.exit(1)

    # Load all YAML files into a dictionary
    config_data = {}
    for yaml_file in yaml_files:
        try:
            with open(yaml_file, 'r') as file:
                data = yaml.safe_load(file)
                if data is not None:
                    config_data.update(data)
        except Exception as e:
            print(f"Error loading YAML file {yaml_file}: {e}")
            sys.exit(1)
    return config_data
