#!/usr/bin/env python
from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

setup(**generate_distutils_setup(
    packages=["dual_elfin03_adaptive_compliance"],
    package_dir={"": "src"}))
