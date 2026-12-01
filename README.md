# Yellow Car Detection and Tracking

Detects, colour-classifies and tracks yellow cars in images and video with OpenCV. A pretrained MobileNet SSD finds cars, an HSV colour filter decides which ones are yellow, and a CSRT tracker with ORB-based re-identification follows each yellow car across frames. Each car keeps the same ID even after it is briefly hidden. Built as an MSc Computer Vision project at Aberystwyth University (first-class mark).

![Detection output: the yellow car is boxed and labelled, other cars are marked in green](docs/demo-detection.jpg)

## How it works

1. **Detection:** each frame is passed through a MobileNet SSD (Caffe, trained on the 20 PASCAL VOC classes), keeping only `car` detections above a confidence threshold.
2. **Colour classification:** each detected car region is blurred, converted to HSV and thresholded for yellow hues. A car counts as yellow when enough of its pixels fall inside the yellow range.
3. **Tracking (video):** every yellow car gets an OpenCV CSRT tracker and a persistent ID. New detections are matched to existing tracks by IoU, centre distance and box size, which avoids double counting.
4. **Re-identification:** ORB keypoint descriptors are stored for each tracked car. When a car disappears (behind another vehicle, for example) and a new yellow car is detected, its descriptors are matched against recently lost tracks with a brute-force Hamming matcher, so it gets its original ID back.
5. **Visual odometry (experimental):** ORB features between consecutive frames give an essential matrix and `recoverPose`, which estimates how the camera moves. This is the front end of a basic monocular SLAM pipeline.

## Project structure

```
Codes/
  Yellow_car_detection_images.py   Detection and colour classification on a single image
  Yellow_car_detection_videos.py   Detection, tracking, re-identification and visual odometry on video
models/                            MobileNet SSD prototxt and weights
images/                            Sample images
docs/                              README assets
```

## Setup

```bash
pip install -r requirements.txt
```

`requirements.txt` pins OpenCV below version 5: OpenCV 5 removed `cv.dnn.readNetFromCaffe`, which the model loader uses. The contrib package is needed for the CSRT tracker.

## Usage

```bash
# Image: uses a bundled sample if no path is given
python Codes/Yellow_car_detection_images.py images/yellow-mini.jpeg

# Video: pass any video file (press q to quit)
python Codes/Yellow_car_detection_videos.py path/to/video.mp4
```

The scripts open OpenCV display windows, so run them on a machine with a desktop session.

## Limitations and next steps

- HSV thresholds are fixed, so strong shadows, sunset light or yellow-tinted footage can cause misses or false positives
- MobileNet SSD is fast but dated; a modern detector such as YOLOv8 would raise recall for small or distant cars
- The visual odometry has no loop closure or global optimisation, so drift builds up over long clips
