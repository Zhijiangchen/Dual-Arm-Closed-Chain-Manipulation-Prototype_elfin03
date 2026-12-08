"""Invert the transport controller's measured grasp and compliance mapping."""
import numpy as np


def check_transport_orientation(left, right, initial_left, initial_right, limit_degrees):
    errors = []
    for actual, initial in ((left, initial_left), (right, initial_right)):
        rotation = np.asarray(actual)[:3, :3].dot(np.asarray(initial)[:3, :3].T)
        errors.append(float(np.degrees(np.arccos(np.clip((np.trace(rotation)-1.)/2., -1., 1.)))))
    if not np.all(np.isfinite(errors)) or max(errors) > limit_degrees:
        raise ValueError('Transport orientation drift: left=%.4f right=%.4f limit=%.4f degrees' %
                         (errors[0], errors[1], limit_degrees))
    return errors


def placed_object_pose(world_tcp, object_tcp, delta, delta_initial):
    # transport_grasp_target adds this displacement along the current TCP Z.
    rigid_tcp = np.asarray(world_tcp, dtype=float).reshape(4, 4).copy()
    rigid_tcp[:3, 3] -= rigid_tcp[:3, 2] * ((float(delta)-float(delta_initial))/2.)
    return np.linalg.solve(np.asarray(object_tcp, dtype=float).T, rigid_tcp.T).T
