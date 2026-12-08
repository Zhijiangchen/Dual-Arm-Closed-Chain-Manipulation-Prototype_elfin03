#!/usr/bin/env python
from distutils.core import setup

from catkin_pkg.python_setup import generate_distutils_setup

setup_args = generate_distutils_setup(
    packages=[
        "dual_elfin03_planner",
        "dual_elfin03_planner.visualization",
    ],
    package_dir={"": "src"},
)

setup(**setup_args)
