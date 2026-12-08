#!/usr/bin/env python3
"""Unified Docker build/check/run. Host uses only Python's standard library."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parent.parent


def prepare_output(root):
    # Create the bind source as the invoking host user, before Docker can
    # create it as root. Also detect directories left by older check runs.
    data = root/'outputs'/'visual_grasp'
    try:
        data.mkdir(parents=True, exist_ok=True)
        probe = data/('.write-check-'+uuid.uuid4().hex)
        with probe.open('x'):
            pass
        probe.unlink()
        with (data/'session.lock').open('a'):
            pass
    except PermissionError as exc:
        raise RuntimeError(
            'Visual output is not writable: {}. Repair directory ownership '
            'as described in README.md, then retry without sudo.'.format(data)) from exc
    return data


def compose(root, nvidia=False):
    files = ['docker-compose.yml', 'docker-compose.hps.yml', 'docker-compose.vision.yml']
    if nvidia: files.append('docker-compose.nvidia.yml')
    cmd = ['docker', 'compose', '--project-name', 'rrt_connect', '--project-directory', str(root/'docker')]
    for name in files: cmd += ['-f', str(root/'docker'/name)]
    return cmd


def fresh_pose(data, started, now):
    try:
        stamp = float(data['capture_time_unix'])
        return (math.isfinite(stamp) and started <= stamp <= now and now-stamp <= 5 and
                data.get('units') == 'm' and data.get('quality', {}).get('consistent') is True)
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def validate_box6d(path):
    required = [
        'envs/foundationpose_env.tar.gz',
        'FoundationPose/live_pose_server.py',
        'FoundationPose/weights/2024-01-11-20-02-45/model_best.pth',
        'FoundationPose/weights/2023-10-28-18-33-37/model_best.pth',
        'datasets/box_d415/models/box3_m.obj',
        'nvdiffrast-main/setup.py',
    ]
    missing = [name for name in required if not (path/name).is_file()]
    if missing:
        raise ValueError('Incomplete BOX6D_PATH {}: missing {}'.format(path, ', '.join(missing)))


class Session:
    def __init__(self, root, session_id, vision_only, nvidia, launch_args, class_id=0, no_display=False):
        self.root, self.session_id = root, session_id
        self.vision_only, self.nvidia = vision_only, nvidia
        self.class_id = class_id
        self.no_display = no_display
        self.launch_args = list(launch_args)
        protected = {'pose_file', 'target_source', 'left_handeye', 'right_handeye', 'visual_config'}
        for arg in launch_args:
            if ':=' not in arg or arg.split(':=', 1)[0] in protected:
                raise ValueError('Invalid or reserved roslaunch argument: '+arg)
        self.names = ['rrt_vision_'+session_id, 'rrt_ros_'+session_id]
        self.folder = root/'outputs'/'visual_grasp'/session_id
        self.pose = '/visual_data/'+session_id+'/latest_pose.json'

    def commands(self):
        base = compose(self.root, self.nvidia)
        camera = base+['run', '--rm', '--no-deps', '--name', self.names[0], 'vision',
            'python', '/opt/rrt_visual_grasp/scripts/start_visual_cycle.py',
            '--capture-only', '--output', self.pose, '--class-id', str(self.class_id)]
        if self.no_display: camera.append('--no-display')
        package = 'rrt_visual_grasp' if self.vision_only else 'dual_elfin03_bringup'
        launch = 'visual_grasp.launch' if self.vision_only else 'real_stage1234.launch'
        config = '/opt/dual_elfin03_project/src/rrt_visual_grasp/config/'
        ros = base+['run', '--rm', '--no-deps', '-T', '--name', self.names[1], 'melodic',
            'roslaunch', package, launch, 'pose_file:='+self.pose,
            'left_handeye:='+config+'left_eye_to_hand.json',
            'right_handeye:='+config+'right_eye_to_hand.json',
            'visual_config:='+config+'visual_grasp.yaml']
        if not self.vision_only: ros += ['target_source:=vision', 'finish_cycle:=true']
        return camera, ros+self.launch_args

    def stop(self, children):
        # Stopping only this invocation's named containers also terminates remote
        # roslaunch; terminating the local Compose client alone is insufficient.
        for name in reversed(self.names):
            try:
                subprocess.run(['docker', 'stop', '--time', '15', name],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
            except (OSError, subprocess.TimeoutExpired):
                print('Could not stop container '+name+'; inspect docker ps', file=sys.stderr)
        for child in children:
            try: child.wait(timeout=5)
            except subprocess.TimeoutExpired: child.terminate()

    def run(self, wait_seconds):
        self.folder.mkdir(parents=True, exist_ok=False)
        children = []
        try:
            print('Session containers: {} / {}'.format(*self.names), flush=True)
            camera_cmd, ros_cmd = self.commands()
            children.append(subprocess.Popen(camera_cmd, cwd=str(self.root)))
            print('Waiting for SSH login and first fresh cloud pose...', flush=True)
            deadline = time.monotonic()+wait_seconds
            started = time.time()
            while time.monotonic() < deadline:
                if children[0].poll() is not None: raise RuntimeError('Vision container exited before ROS startup')
                try:
                    data = json.loads((self.folder/'latest_pose.json').read_text())
                    if fresh_pose(data, started, time.time()):
                        break
                except (OSError, ValueError, KeyError): pass
                time.sleep(.2)
            else: raise RuntimeError('No fresh pose before startup timeout')
            print('Fresh pose received; starting ROS container', flush=True)
            children.append(subprocess.Popen(ros_cmd, cwd=str(self.root)))
            while children[1].poll() is None:
                if children[0].poll() is not None: raise RuntimeError('Vision container stopped; stopping this ROS session')
                time.sleep(.2)
            if children[1].returncode: raise RuntimeError('ROS container exited with '+str(children[1].returncode))
        finally:
            self.stop(children)


class LocalSession(Session):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.names.insert(0, 'rrt_pose_'+self.session_id)

    def commands(self):
        base = compose(self.root, self.nvidia)+['-f', str(self.root/'docker'/'docker-compose.local-pose.yml')]
        pose = base+['run', '--rm', '--no-deps', '-T', '--name', self.names[0], 'local_pose']
        camera = base+['run', '--rm', '--no-deps', '--name', self.names[1], 'vision',
            'python', '/opt/rrt_visual_grasp/scripts/cloud_capture.py',
            '--url', 'http://127.0.0.1:18765', '--model', '/opt/rrt_visual_grasp/models/box_segment.pt',
            '--output', self.pose, '--class-id', str(self.class_id)]
        if self.no_display: camera.append('--no-display')
        _, ros = super().commands()
        return pose, camera, ros

    def run(self, wait_seconds):
        import socket
        try:
            with socket.create_connection(('127.0.0.1', 18765), timeout=.5):
                raise RuntimeError('Port 18765 is already occupied; stop the other FoundationPose service')
        except OSError:
            pass
        self.folder.mkdir(parents=True, exist_ok=False)
        children = []
        try:
            pose_cmd, camera_cmd, ros_cmd = self.commands()
            print('Starting local FoundationPose GPU service...', flush=True)
            children.append(subprocess.Popen(pose_cmd, cwd=str(self.root)))
            deadline = time.monotonic()+wait_seconds
            while time.monotonic() < deadline:
                if children[0].poll() is not None:
                    raise RuntimeError('Local FoundationPose exited; inspect container output')
                try:
                    with socket.create_connection(('127.0.0.1', 18765), timeout=1): break
                except OSError: time.sleep(.5)
            else: raise RuntimeError('Local FoundationPose startup timeout')
            print('Local FoundationPose ready; starting D415 capture', flush=True)
            children.append(subprocess.Popen(camera_cmd, cwd=str(self.root)))
            started = time.time()
            while time.monotonic() < deadline:
                if any(child.poll() is not None for child in children):
                    raise RuntimeError('Local pose or vision container exited before ROS startup')
                try:
                    data = json.loads((self.folder/'latest_pose.json').read_text())
                    if fresh_pose(data, started, time.time()): break
                except (OSError, ValueError, KeyError): pass
                time.sleep(.2)
            else: raise RuntimeError('No fresh local pose before startup timeout')
            print('Fresh local pose received; starting ROS container', flush=True)
            children.append(subprocess.Popen(ros_cmd, cwd=str(self.root)))
            while children[2].poll() is None:
                if children[0].poll() is not None or children[1].poll() is not None:
                    raise RuntimeError('Local pose or D415 capture stopped')
                time.sleep(.2)
            if children[2].returncode:
                raise RuntimeError('ROS container exited with '+str(children[2].returncode))
        finally:
            self.stop(children)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'check', 'run', 'vision-only', 'config'])
    parser.add_argument('--nvidia', action='store_true', help='Retain existing NVIDIA overlay for the ROS container')
    parser.add_argument('--cloud', action='store_true', help='Use legacy SSH cloud inference')
    parser.add_argument('--class-id', type=int, default=0)
    parser.add_argument('--no-display', action='store_true', help='Disable live segmentation/pose window')
    parser.add_argument('--startup-timeout', type=float, default=600)
    args, extra = parser.parse_known_args()
    if sys.platform != 'linux': parser.error('Run on the Ubuntu/Linux host connected to the D415')
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        parser.error('startup-timeout must be finite and positive')
    if args.class_id < 0: parser.error('class-id must be nonnegative')
    if extra and args.command not in ('run', 'vision-only'): parser.error('Unexpected arguments: '+str(extra))
    if not args.cloud and args.command in ('build', 'check', 'run', 'vision-only'):
        if not os.environ.get('BOX6D_PATH') or not Path(os.environ['BOX6D_PATH']).is_dir():
            parser.error('Set BOX6D_PATH to the local box6d directory on the Ubuntu host')
        validate_box6d(Path(os.environ['BOX6D_PATH']))
    base = compose(ROOT, args.nvidia)
    if args.command == 'config': return subprocess.call(base+['config'])
    subprocess.run(['docker', 'info'], stdout=subprocess.DEVNULL, check=True)
    if args.command == 'build':
        if not args.cloud: base += ['-f', str(ROOT/'docker'/'docker-compose.local-pose.yml')]
        return subprocess.call(base+['build', 'melodic', 'vision']+([] if args.cloud else ['local_pose']))
    data = prepare_output(ROOT)
    if args.command == 'check':
        subprocess.run(base+['run', '--rm', '--no-deps', '-T', 'melodic',
                            '/docker/scripts/preflight_melodic.sh'], check=True)
        status = subprocess.call(base+['run', '--rm', '--no-deps', '-T', 'vision'])
        if status or args.cloud: return status
        local_base = base+['-f', str(ROOT/'docker'/'docker-compose.local-pose.yml')]
        return subprocess.call(local_base+['run', '--rm', '--no-deps', '-T', 'local_pose', '--check'])
    import fcntl
    with (data/'session.lock').open('a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: raise RuntimeError('Another visual cycle is already running for this project')
        session = (Session if args.cloud else LocalSession)(ROOT, uuid.uuid4().hex[:12], args.command == 'vision-only', args.nvidia, extra, args.class_id, args.no_display)
        def interrupted(signum, frame): raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, interrupted)
        session.run(args.startup_timeout)
    return 0


if __name__ == '__main__':
    try: sys.exit(main())
    except KeyboardInterrupt: sys.exit(130)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print('ERROR: '+str(exc), file=sys.stderr); sys.exit(1)
