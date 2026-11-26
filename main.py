#!/usr/bin/env python3
"""Start the ImgLint API and configure native library thread limits."""

import os
import sys
import uvicorn

# Limit OpenCV and numerical libraries to one thread per process.
import cv2
import numpy as np
cv2.setNumThreads(1)

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

sys.path.append(os.path.dirname(__file__))

from src.config.config import Config
from src.api.app import create_app


def main():
    """Run the configured FastAPI application with Uvicorn."""
    config = Config()
    
    app = create_app(config)
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8002,
        log_level="info"
    )


if __name__ == "__main__":
    main()
