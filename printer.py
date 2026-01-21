import argparse
import pathlib
import re
import sys
import json
import scripts
import scipy.sparse.linalg

import numpy as np
import networkx as nx
import scipy.sparse as sp
import mlp.dataset as dataset
import matrix as mx

print("Script is Running with Python version:", sys.version)