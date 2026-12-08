"""File handshake shared by the Python 2 ROS node and Python 3 camera worker."""
import json
import errno
import os
import time
import uuid


def write_json(path, data):
    temporary = path+'.tmp'
    with open(temporary, 'w') as stream:
        json.dump(data, stream)
    os.rename(temporary, path)


def read_command(pose_file):
    try:
        with open(pose_file+'.control.json') as stream:
            command = json.load(stream)
    except IOError as exc:
        if exc.errno != errno.ENOENT: raise
        return {'state': 'running', 'token': 'bootstrap'}
    if command.get('state') not in ('running', 'paused') or not command.get('token'):
        raise ValueError('Invalid camera control command')
    return command


def request(pose_file, state):
    if state not in ('running', 'paused'): raise ValueError('Invalid camera state')
    command = {'state': state, 'token': uuid.uuid4().hex}
    write_json(pose_file+'.control.json', command)
    return command


def acknowledge(pose_file, command):
    write_json(pose_file+'.state.json', command)


def wait_paused(pose_file, command, timeout=190., shutdown=lambda: False):
    deadline = time.time()+timeout
    while time.time() < deadline and not shutdown():
        try:
            with open(pose_file+'.state.json') as stream:
                if json.load(stream) == command and command['state'] == 'paused': return
        except (IOError, ValueError): pass
        time.sleep(.1)
    raise RuntimeError('Vision worker did not acknowledge pause; planning will not start')
