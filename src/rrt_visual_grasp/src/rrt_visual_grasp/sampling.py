"""Bounded fresh-frame sampling; no robot or ROS side effects."""
import time
from .pose_window import PoseWindow


def collect_window(read, params, report, shutdown, clock=time.time, sleep=time.sleep):
    attempts = params.get('sampling_max_attempts', 3)
    if isinstance(attempts, bool) or int(attempts) != attempts or not 1 <= attempts <= 10:
        raise ValueError('sampling_max_attempts must be an integer in [1, 10]')
    history = []
    for attempt in range(1, int(attempts)+1):
        earliest = clock()
        deadline = earliest+120.
        window = None
        last = None
        errors = 0
        last_error = None
        while not shutdown():
            now = clock()
            if now > deadline: break
            try:
                data = read()
                if window is None:
                    stamp = float(data['capture_time_unix'])
                    if earliest <= stamp <= now:
                        candidate = PoseWindow(stamp, params.get('window_seconds', 20.),
                            params.get('minimum_samples', 5), params.get('max_age', 5.),
                            cad_to_object=params.get('T_cad_object'),
                            center_cad=params.get('object_center_cad', [0, 0, 0]),
                            cuboid_symmetry=params.get('cuboid_symmetry', False),
                            reference_rotation=params.get('reference_camera_object_rotation'))
                        if candidate.add(data, now):
                            window, last = candidate, data
                            deadline = stamp+window.duration+window.max_age
                            report(dict(status='SAMPLING', attempt=attempt, cycle_start=stamp))
                elif window.add(data, now):
                    last = data
            except (IOError, ValueError, KeyError, TypeError) as exc:
                errors += 1
                last_error = str(exc)
            if window is not None and window.ready(clock()):
                diagnostic = window.diagnostics(clock())
                diagnostic.update(attempt=attempt, previous_attempts=history,
                                  read_or_validation_error_polls=errors,
                                  last_read_or_validation_error=last_error)
                return window, last, diagnostic
            sleep(.05)
        if shutdown(): raise RuntimeError('Sampling interrupted by shutdown')
        diagnostic = window.diagnostics(clock()) if window else dict(
            unmet_conditions=['no_fresh_valid_frame_within_120s'])
        diagnostic.update(attempt=attempt, read_or_validation_error_polls=errors,
                          last_read_or_validation_error=last_error)
        history.append(diagnostic)
        report(dict(status='RETRYING' if attempt < attempts else 'FAILED',
                    attempt=attempt, sampling_diagnostics=diagnostic))
    raise ValueError('Sampling attempts exhausted: '+str(history))
