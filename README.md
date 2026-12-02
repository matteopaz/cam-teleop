# cam-teleop

Open CamTeleop.xcodeproj in Xcode, choose a signing team and the paired iPhone, and run CamTeleop. Enable Developer Mode if Xcode requests it. Allow camera access and leave the app open. Connect a USB data cable and run on macOS:

    python3 receive.py

The receiver uses macOS usbmuxd directly and retries after unplugging. No Wi-Fi, Personal Hotspot, or forwarding utility is required. Use --record run.stereo to save complete packets, --once for a smoke test, or --serial to select one USB device. Ctrl-C stops reception.

Capture prefers the physical rear wide and ultrawide cameras, then tries wide and telephoto. It tries 120, 60, 30 and 24 fps, favoring native formats near 640 pixels wide. Transport or thermal constraints can reduce delivered throughput. A busy sender skips new pairs to bound latency. The receiver prints actual delivered pairs/s.

Each packet starts with a four-byte big-endian JSON byte count, then UTF-8 JSON, then four uncompressed NV12 planes in camera order (Y, UV for each view). Plane byte lengths are stride times planeRows and include row padding. The format field is the numeric FourCC (420f full range or 420v video range). The model field is the hardware identifier. K is the per-frame 3-by-3 intrinsic matrix for the delivered image. T_1_from_0_mm is the row-major 3-by-4 factory transform mapping camera 0 points to camera 1, with translation in millimeters. USB arrival time is unrelated to capture time. Each pts is [value, timescale] in seconds. Sequence counts synchronizer callbacks, including skipped callbacks.

Only complete pairs with identical presentation timestamps and both intrinsic matrices are transmitted. Apple supplies ISP-processed pixel buffers. There is no app-side codec, resizing, or rectification. Exact physical shutter or rolling-shutter row alignment requires independent measurement. Factory extrinsics and intrinsics alone do not correct lens distortion.

Run python3 -m unittest for the receiver framing and truncation test. On hardware, run python3 receive.py --once to see both timestamps and calibration, then run continuously to measure throughput and test unplug/replug.

Each pair includes pitchDeg, rear-camera elevation above the horizon in degrees, for either landscape orientation. Level is 0, straight up is +90, straight down is -90. Core Motion fuses gyro and accelerometer data; no compass or startup zeroing is needed. motionOffsetMs is the selected motion sample time minus the frame time on the host clock. Both fields are null when no sample is within 50 ms. Video delivery does not wait for motion.
