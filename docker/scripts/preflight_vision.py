#!/usr/bin/env python3
"""Check installed libraries, actual model inference, and optional D415 frames."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', action='store_true')
    parser.add_argument('--model', default='/opt/rrt_visual_grasp/models/box_segment.pt')
    args = parser.parse_args()
    import cv2
    import numpy as np
    import paramiko
    import requests
    import torch
    import torchvision
    import pyrealsense2 as rs
    from ultralytics import YOLO
    print('torch={}, torchvision={}, numpy={}, cv2={}, paramiko={}, requests={}'.format(
        torch.__version__, torchvision.__version__, np.__version__, cv2.__version__,
        paramiko.__version__, requests.__version__), flush=True)
    if not Path(args.model).is_file(): raise RuntimeError('Missing segmentation model')
    model = YOLO(args.model)
    if model.task != 'segment': raise RuntimeError('Expected segmentation weights')
    model.predict(np.zeros((480, 640, 3), dtype=np.uint8), device='cpu', verbose=False)
    print('Model load and CPU inference OK', flush=True)
    if args.camera:
        devices = rs.context().query_devices()
        if len(devices) != 1:
            raise RuntimeError('Expected one connected D415; found {}'.format(len(devices)))
        name = devices[0].get_info(rs.camera_info.name)
        if 'D415' not in name: raise RuntimeError('Expected D415, found '+name)
        camera = rs.pipeline(); config = rs.config()
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        camera.start(config)
        try:
            frames = rs.align(rs.stream.color).process(camera.wait_for_frames(10000))
            if not frames.get_color_frame() or not frames.get_depth_frame():
                raise RuntimeError('Missing aligned RGB/depth')
            print('D415 aligned RGB-D capture OK', flush=True)
        finally: camera.stop()


if __name__ == '__main__': main()
