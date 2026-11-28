from desktop.app import launch
from utils.logging_config import configure_logging

if __name__ == "__main__":
    configure_logging("ERROR")
    raise SystemExit(launch())
