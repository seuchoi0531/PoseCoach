"""Unified entry point for the webcam mapping prototype."""
from pathlib import Path
import sys
if __package__ in (None,''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prototype.live_app import main
if __name__ == '__main__':
    main()
