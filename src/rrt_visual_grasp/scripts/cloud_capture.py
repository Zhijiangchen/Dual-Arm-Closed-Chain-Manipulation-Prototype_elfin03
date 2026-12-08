#!/usr/bin/env python3
"""Python 3 camera process; no ROS imports, atomic JSON IPC to Melodic."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from rrt_visual_grasp.capture_gate import read_command, acknowledge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--class-id', type=int, default=0)
    parser.add_argument('--no-display', action='store_true')
    args = parser.parse_args()
    import cv2
    import numpy as np
    import pyrealsense2 as rs
    import requests
    from ultralytics import YOLO
    model = YOLO(args.model)
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    camera = rs.pipeline(); config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    profile = camera.start(config)
    camera_running = True
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    session = requests.Session(); session.trust_env = False
    reset = True
    pool = ThreadPoolExecutor(max_workers=1)
    future = None
    overlay = np.zeros((480, 640, 3), dtype=np.uint8)
    status = 'Waiting for cloud pose'
    received_capture = None
    frame_timeouts = 0
    window_name = 'D415 segmentation | FoundationPose - Q quit, R reset'

    def infer(bgr, depth_m, k, mask, reset_flag, captured):
        buf = io.BytesIO()
        np.savez_compressed(buf, rgb=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                            depth=depth_m, K=k, mask=mask, reset=np.array(reset_flag))
        response = session.post(args.url, data=buf.getvalue(), timeout=(5, 180))
        response.raise_for_status()
        data = response.json()
        data.update(capture_time_unix=captured, received_time_unix=time.time(), class_id=args.class_id)
        return data

    try:
        while True:
            command = read_command(str(output))
            if command['state'] == 'paused':
                if camera_running:
                    camera.stop(); camera_running = False
                    if not args.no_display: cv2.destroyAllWindows()
                    print('Vision paused: no capture, segmentation or new cloud requests', flush=True)
                # Drain the single in-flight request before acknowledging. Its
                # result is discarded and cannot become the next cycle's pose.
                if future is not None:
                    if not future.done():
                        time.sleep(.1); continue
                    future = None
                acknowledge(str(output), command)
                while read_command(str(output)) == command:
                    time.sleep(.1)
                continue
            if not camera_running:
                profile = camera.start(config); camera_running = True
                scale = profile.get_device().first_depth_sensor().get_depth_scale()
                reset = True
                received_capture = None
                overlay = np.zeros((480, 640, 3), dtype=np.uint8)
                status = 'New cycle: waiting for cloud pose'
                print('Vision resumed for a new sample window', flush=True)
            # Keep acquiring/displaying frames while the single cloud RPC runs.
            try:
                frames = align.process(camera.wait_for_frames(10000))
            except RuntimeError as exc:
                if 'Frame didn\'t arrive' not in str(exc):
                    raise
                frame_timeouts += 1
                if frame_timeouts >= 3:
                    raise RuntimeError('D415 produced no frames after 3 attempts; check USB connection and camera ownership') from exc
                print('D415 frame timeout %d/3; restarting camera' % frame_timeouts, flush=True)
                camera.stop(); camera_running = False
                time.sleep(2)
                profile = camera.start(config); camera_running = True
                scale = profile.get_device().first_depth_sensor().get_depth_scale()
                align = rs.align(rs.stream.color)
                continue
            frame_timeouts = 0
            captured = time.time()
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth: continue
            bgr = np.asanyarray(color.get_data()).copy()
            result = model.predict(bgr, conf=.7, classes=[args.class_id], retina_masks=True, verbose=False)[0]
            if future is not None and future.done():
                try:
                    data = future.result()
                    encoded = data.pop('image', None)
                    overlay = np.zeros((480, 640, 3), dtype=np.uint8)
                    if encoded:
                        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_COLOR)
                        if decoded is not None:
                            overlay = cv2.resize(decoded, (640, 480))
                            cv2.imwrite(str(output.parent/'latest_overlay.jpg'), overlay)
                    center = data.get('center_camera_m')
                    status = ('Center mm: %.1f %.1f %.1f' % tuple(np.asarray(center)*1000)
                              if center is not None else 'Center unavailable')
                    received_capture = data['capture_time_unix']
                    # Keep every response, including rejected quality, for diagnosis.
                    with (output.parent/'pose_history.jsonl').open('a', encoding='utf-8') as history:
                        history.write(json.dumps(data)+'\n')
                    temp = output.with_suffix('.tmp')
                    temp.write_text(json.dumps(data), encoding='utf-8')
                    os.replace(str(temp), str(output))
                    print(status+' | quality='+str(data.get('quality', {})), flush=True)
                except (requests.RequestException, ValueError) as exc:
                    status = 'Inference failed: '+str(exc)
                    print(status, flush=True); reset = True
                future = None
            valid_target = result.masks is not None and len(result.boxes) == 1
            if not valid_target:
                reset = True
            elif future is None:
                mask = result.masks.data[0].cpu().numpy().astype(np.uint8)
                mask = cv2.resize(mask, (640, 480), interpolation=cv2.INTER_NEAREST)
                intr = color.profile.as_video_stream_profile().intrinsics
                k = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float32)
                future = pool.submit(infer, bgr,
                    np.asanyarray(depth.get_data()).astype(np.float32)*scale,
                    k, mask, reset, captured)
                reset = False
            if not args.no_display:
                view = result.plot()
                right = overlay.copy()
                for line, label in enumerate([status,
                        'Capture age: %.1f s' % (time.time()-received_capture) if received_capture else 'Waiting',
                        'Single target OK' if valid_target else 'Waiting for exactly one target']):
                    cv2.putText(right, label[:85], (10, 25+25*line),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 255), 1)
                cv2.imshow(window_name, np.hstack((view, right)))
                key = cv2.waitKey(1) & 255
                if key in (ord('q'), 27): break
                if key == ord('r'): reset = True
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1: break
    finally:
        if camera_running: camera.stop()
        if not args.no_display: cv2.destroyAllWindows()
        pool.shutdown(wait=True)
        session.close()


if __name__ == '__main__': main()
