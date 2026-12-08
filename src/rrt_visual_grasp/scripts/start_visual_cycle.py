#!/usr/bin/env python3
"""Interactive SSH tunnel + local D415 + real_stage1234 launcher (Linux)."""
import argparse
import base64
import getpass
import hashlib
import os
from pathlib import Path
import select
import shlex
import signal
import socketserver
import subprocess
import sys
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent.parent
    parser.add_argument('--model', default=str(root/'models/box_segment.pt'))
    parser.add_argument('--left-handeye', default=str(root/'config/left_eye_to_hand.json'))
    parser.add_argument('--right-handeye', default=str(root/'config/right_eye_to_hand.json'))
    parser.add_argument('--visual-config', default=str(root/'config/visual_grasp.yaml'))
    parser.add_argument('--class-id', type=int, default=0)
    parser.add_argument('--no-display', action='store_true')
    parser.add_argument('--output', default=str(Path.home()/'.ros/rrt_visual_grasp/latest_pose.json'))
    parser.add_argument('--remote-python', default='/root/miniconda3/envs/foundationpose/bin/python')
    parser.add_argument('--remote-root', default='/mnt/box6d/FoundationPose')
    parser.add_argument('--vision-only', action='store_true')
    parser.add_argument('--capture-only', action='store_true',
                        help='Docker vision worker: SSH and D415 only; ROS runs in its own container')
    args, launch_args = parser.parse_known_args()
    if args.capture_only and (args.vision_only or launch_args):
        parser.error('capture-only does not accept ROS launch options')
    for value in [args.model, args.left_handeye, args.right_handeye, args.visual_config]:
        if not Path(value).is_file(): parser.error('Missing file: '+value)
    if any(not arg or ':=' not in arg for arg in launch_args): parser.error('Extra arguments must be roslaunch name:=value')
    import paramiko
    host = input('SSH host: ').strip()
    port = int(input('SSH port [22]: ').strip() or '22')
    user = input('SSH user [root]: ').strip() or 'root'
    known_hosts = Path.home()/'.ssh/known_hosts'
    known_hosts.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    ssh = paramiko.SSHClient(); ssh.load_system_host_keys()
    if known_hosts.exists(): ssh.load_host_keys(str(known_hosts))

    class ConfirmHostKey(paramiko.MissingHostKeyPolicy):
        def missing_host_key(self, client, hostname, key):
            fingerprint = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')
            print('First connection to {}: {} SHA256:{}'.format(hostname, key.get_name(), fingerprint), flush=True)
            if input('Verify this fingerprint with your server. Trust and save? [yes/no]: ').strip() != 'yes':
                raise paramiko.SSHException('Unknown host key rejected')
            client.get_host_keys().add(hostname, key.get_name(), key)
            client.save_host_keys(str(known_hosts))
    ssh.set_missing_host_key_policy(ConfirmHostKey())
    password = getpass.getpass('SSH password: ')
    children = []; forward = None
    try:
        ssh.connect(host, port=port, username=user, password=password, look_for_keys=False,
                    allow_agent=False, timeout=20, auth_timeout=30, banner_timeout=30)
        password = None
        transport = ssh.get_transport(); transport.set_keepalive(30)
        remote_code = '''import socket,subprocess,time,pathlib,sys,fcntl
root=pathlib.Path(sys.argv[1]); script=root/'live_pose_server.py'
if not script.is_file(): raise RuntimeError('Missing server: '+str(script))
def listening():
    try:
        with socket.create_connection(('127.0.0.1',18765),timeout=2): return True
    except OSError: return False
with (root/'live_start.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not listening():
        with (root/'live_server.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u',str(script)],cwd=str(root),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(180):
            if listening(): break
            if child.poll() is not None: raise RuntimeError('Server exited; inspect live_server.log')
            time.sleep(1)
        else: raise RuntimeError('Server startup timeout')
print('FoundationPose service ready',flush=True)
'''
        command = ' '.join(shlex.quote(x) for x in [args.remote_python, '-u', '-c', remote_code, args.remote_root])
        _, stdout, stderr = ssh.exec_command(command, timeout=220)
        output, errors = stdout.read().decode(), stderr.read().decode()
        if stdout.channel.recv_exit_status(): raise RuntimeError(errors or output)
        print(output, flush=True)

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                channel = transport.open_channel('direct-tcpip', ('127.0.0.1', 18765), self.client_address, timeout=10)
                try:
                    while transport.is_active():
                        for source in select.select([self.request, channel], [], [], 1)[0]:
                            data = source.recv(65536)
                            if not data: return
                            (channel if source is self.request else self.request).sendall(data)
                finally: channel.close()

        class Server(socketserver.ThreadingTCPServer):
            daemon_threads = True
            allow_reuse_address = True

        forward = Server(('127.0.0.1', 0), Handler)
        threading.Thread(target=forward.serve_forever, daemon=True).start()
        capture = subprocess.Popen([sys.executable, '-u', str(Path(__file__).with_name('cloud_capture.py')),
            '--url', 'http://127.0.0.1:'+str(forward.server_address[1]), '--model', str(Path(args.model).resolve()),
            '--output', str(Path(args.output).resolve()), '--class-id', str(args.class_id)]
            + (['--no-display'] if args.no_display else []))
        children.append(capture)
        if args.capture_only:
            while capture.poll() is None:
                if not transport.is_active(): raise RuntimeError('SSH connection lost')
                time.sleep(.5)
            raise RuntimeError('D415 capture exited with '+str(capture.returncode))
        command = ['roslaunch', 'rrt_visual_grasp' if args.vision_only else 'dual_elfin03_bringup',
                   'visual_grasp.launch' if args.vision_only else 'real_stage1234.launch',
                   'pose_file:='+str(Path(args.output).resolve()),
                   'left_handeye:='+str(Path(args.left_handeye).resolve()),
                   'right_handeye:='+str(Path(args.right_handeye).resolve()),
                   'visual_config:='+str(Path(args.visual_config).resolve())]
        if not args.vision_only: command += ['target_source:=vision', 'finish_cycle:=true']
        command += launch_args
        launch = subprocess.Popen(command); children.append(launch)
        while launch.poll() is None:
            if capture.poll() is not None or not transport.is_active():
                raise RuntimeError('Camera or SSH process stopped')
            time.sleep(.5)
        if launch.returncode: raise RuntimeError('roslaunch failed with '+str(launch.returncode))
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
                try: child.wait(timeout=10)
                except subprocess.TimeoutExpired: child.kill(); child.wait()
        if forward: forward.shutdown(); forward.server_close()
        ssh.close()


if __name__ == '__main__':
    def stop(signum, frame): raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, stop)
    try: main()
    except KeyboardInterrupt: pass
