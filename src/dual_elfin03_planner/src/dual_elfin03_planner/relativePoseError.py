#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Python conversion of MATLAB relativePoseError(Tab, TabDes).

The project function so3Log is kept as an external dependency until its
original MATLAB implementation is supplied for one-to-one conversion.
"""

from __future__ import print_function

import numpy as np
from so3Log import so3Log


def relativePoseError(Tab, TabDes):

    Tab = np.asarray(Tab, dtype=float)
    TabDes = np.asarray(TabDes, dtype=float)

    p = Tab[0:3, 3]

    pDes = TabDes[0:3, 3]

    R = Tab[0:3, 0:3]

    RDes = TabDes[0:3, 0:3]

    ep = p - pDes

    eR = so3Log(np.dot(R, RDes.T))

    e = np.vstack((
        np.asarray(ep, dtype=float).reshape(3, 1),
        np.asarray(eR, dtype=float).reshape(3, 1)
    ))

    return e
