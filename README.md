# cam-teleop

Open CamTeleop.xcodeproj in Xcode, choose a signing team and the paired iPhone, and run CamTeleop. Enable Developer Mode if Xcode requests it. Allow camera access and leave the app open. Connect a USB data cable. For the split-screen live view, run on macOS:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python viewer.py

Open http://127.0.0.1:8766 in Chrome. Both panes stay black until a synchronized pair arrives. The viewer reconnects automatically after unplugging. Use --port to change the HTTP port or --serial to select a phone.

For command-line reception or recording, stop the viewer and run:

    python3 receive.py

The receiver uses macOS usbmuxd directly and retries after unplugging. No Wi-Fi, Personal Hotspot, or forwarding utility is required. Use --record run.stereo to save complete packets, --once for a smoke test, or --serial to select one USB device. Ctrl-C stops reception.

Capture routes the wide and ultrawide constituent ports of one virtual rear camera to separate outputs in a MultiCam session, or the wide and telephoto constituent ports, favoring wide and ultrawide when capture modes tie. The virtual camera synchronizes sensor readout at the frame centers. The default requests 1920 × 1080 per lens at the highest supported rate up to 60 FPS. Two low-latency VideoToolbox H.264 encoders target 20 Mb/s per eye with frame reordering disabled. Both encoders receive images from the same synchronized collection. The sender bounds outstanding work to two complete pairs. The receiver prints actual delivered pairs/s.

On devices that support additional video outputs, encoding can begin before the synchronizer delivers its collection. The sender uses an early result only when its lens, presentation timestamp, pixel format, color information, and active NV12 pixels match the confirmed frame. Each H.264 stream must also have a continuous reference chain or a new keyframe. Missing or incompatible early results use the regular encoder. Pass --no-preencode to the iPhone app to use only the original two outputs. If the callbacks indicate different capture cycles, the app restores the original capture graph before continuing.

Use the iPhone launch argument --raw for uncompressed NV12 at maximum resolution, or --raw --max-fps to prioritize frame rate. Both modes retain hardware-synchronized capture.

Each USB packet starts with a four-byte big-endian JSON byte count and a UTF-8 JSON header. With codec set to h264-annexb, two Annex B access units follow in camera order. encodedBytes contains their individual sizes. Each new USB connection starts a new decoder chain with keyframes and parameter sets. Recording preserves this wire format. In raw mode the header is followed by four NV12 planes (Y, UV per view), with each plane sized as stride times planeRows.

The viewer decodes both eyes in sequence order on the Mac before publishing a pair. Its local /pair endpoint serves NV12 for either transport and retains per-eye timestamps and calibration. For H.264, preencodedViews indicates which early results passed verification. captureToPacketMs measures from the wide camera’s timestamp to packet preparation on the phone’s host clock. encodeMs spans the first encoder submission to completion of both access units. The Mac starts decoding the wide view while receiving the second view. decodeMs spans the first decode submission to readiness of both NV12 views. The stages overlap. Camera-to-screen timing needs a separate display measurement. The format field is the numeric pixel FourCC (420f full range or 420v video range). The model field is the hardware identifier. K is the per-frame 3-by-3 intrinsic matrix for the delivered image. T_1_from_0_mm is the row-major 3-by-4 factory transform mapping camera 0 points to camera 1, with translation in millimeters. USB arrival time is unrelated to capture time. Each pts is [value, timescale] in seconds. Sequence counts synchronizer callbacks, including skipped callbacks.

By default the sender transmits complete pairs from the same AVFoundation synchronized collection with both intrinsic matrices. The optional iPhone launch argument `--pair-on-arrival` takes the two constituent video callbacks from the same hardware-synchronized virtual camera and pairs their original samples by timestamp. It drops unmatched frames and records the selected path in `pairing`. To compare formats on a device, `--capture-width 1280` or `--capture-width 640` requests a smaller supported pair, and `--max-fps` requests the fastest supported common rate. Each frame reports the actual format and rate. `captureToPairMs` measures camera timestamp to pair callback. `senderQueueMs` measures waiting for the sender queue. Both original presentation timestamps are preserved and can differ even when the frame centers are synchronized. The virtualCamera field identifies the hardware capture configuration. Apple supplies ISP-processed pixel buffers. The app preserves the native capture dimensions and leaves rectification to the consumer. Exact physical shutter or rolling-shutter row alignment requires independent measurement. Factory extrinsics and intrinsics alone do not correct lens distortion.

Run python3 -m unittest for the receiver framing and truncation test. On hardware, run python3 receive.py --once to see both timestamps and calibration, then run continuously to measure throughput and test unplug/replug.

Each pair includes pitchDeg, rear-camera elevation above the horizon in degrees, for either landscape orientation. Level is 0, straight up is +90, straight down is -90. Core Motion fuses gyro and accelerometer data; no compass or startup zeroing is needed. motionOffsetMs is the selected motion sample time minus the frame time on the host clock. Both fields are null when no sample is within 50 ms. Video delivery does not wait for motion.

## Wide-camera right-hand tracking

Use the tracking environment in this directory. With the camera viewer already streaming, this starts a second loopback viewer for the fitted skeleton and disparity. The tracker can also open the phone directly when the camera viewer is closed.

    .venv-track/bin/python track.py --live --stereo classical --preview-port 8767

Open http://127.0.0.1:8767 for the preview. The yellow skeleton shows the wide-view detector and the colored skeleton shows the registered result. The disparity panel shows the quality-filtered whole-hand map. Dark pixels have no accepted measurement. White points mark a subsample used for registration. The latest machine-readable result is available at http://127.0.0.1:8767/pose.json. Without a right-hand detection the result reports `no_right_hand`. Live mode processes the newest decoded pair and replay processes every saved pair.

### Floating hand playground

Install the browser dependencies once from this directory, then start the tracking preview.

    npm ci --prefix playground
    .venv-track/bin/python track.py --live --stereo classical --preview-port 8767

Open [Hand playground](http://127.0.0.1:8767/playground) in Chrome. Hold your right hand in view of both cameras. The default viewpoint is 0.60 m along the wide camera’s optical axis, looking back at the lens with image-up vertical. Start with your hand about 0.40 m from the phone. Drag to orbit, scroll to zoom out as far as needed, and use **Reset view** to restore the 0.60 m viewpoint.

The playground receives fitted vertices over a persistent binary stream. Each connection receives the triangle indices once and receives them again if topology changes. For each detected hand, the browser writes its current articulated surface directly to MuJoCo mocap positions in meters and calls `mj_forward`. The renderer draws the resulting flex surface. Simulation time stays fixed. Weak stereo fits stay visible. While the hand remains detected, an empty cloud keeps the last stereo placement and updates the fingers. Before the first measurement, the playground shows the articulation at a labeled 400 mm display anchor. Losing the hand clears that anchor history. The playground also works with the replay preview and obtains the mesh independently of the `--mesh` JSONL option. With `--stereo both`, it prefers a supported fit and breaks ties in favor of classical stereo.

### Profile the live playground

Open [the profiling view](http://127.0.0.1:8767/playground?profile), keep it visible, then use **Save profile** to export the latest 4000 frames as JSON. Each sample carries its camera sequence, placement source, mesh visibility, stage durations and Mac-monotonic timestamps in milliseconds. The export summarizes distinct visible presentations of fresh stereo meshes and reports capture-to-paint latency for clock-calibrated live inputs. A recorded input can provide a separate reconstructed capture-to-paint measurement. The ordinary playground omits the browser profiling probes.

With the instrumented phone sender and receiver, a one-byte USB probe brackets the phone clock at packet preparation. The receiver uses the shortest round trip from the last five seconds to map camera capture onto the Mac clock. The browser periodically calibrates its own clock against the preview server. Both half-round-trip values are recorded. Older senders and saved recordings can supply partial timing only.

For a rendered-hand profile, select rows with a new stereo placement, `mesh_in_view`, a calibrated `host.capture` and a `browser_paint`. Subtract capture from paint on **each frame** before computing percentiles. The paint endpoint is the browser-reported time of a visible frame-number marker updated alongside the WebGL draw. `render_submitted` measures the CPU issuing that draw. Panel scanout and physical hand motion before the camera timestamp require an optical measurement. Encoding is included in capture-to-packet, and the reported tracker substages are included in `tracking_total`.

To measure the tracker before the browser, run the following while the playground server is running.

    .venv-track/bin/python profile_tracker.py --seconds 60 --output server-profile.json

The command-line profiler reads the JSON mesh endpoint. The browser profiling view measures the binary stream, MuJoCo update and presentation. It counts new stereo fits, reports weak fits separately, and measures median and 95th-percentile intervals between publications. It also measures each pose's age at publication and when the localhost client has read and decoded the complete mesh response. Capture age requires a calibrated phone clock. Held placements and frames with no hand contribute only to the status counts.

To repeat the measurement on a short recording, run these commands in three terminals. The first keeps the decoded stereo pairs in RAM and serves them at their recorded spacing. Allow the tracker to warm up before starting the profiler. The report can reconstruct capture-to-response age when a saved pair includes its original capture-to-decode duration. It adds that duration to the new processing time for that same pair.

    .venv-track/bin/python profile_tracker.py --serve-recording recordings/live-raw-20261201-215957.stereo --port 8780
    .venv-track/bin/python track.py --live --viewer-url http://127.0.0.1:8780 --preview-port 8771 > /dev/null
    .venv-track/bin/python profile_tracker.py --url http://127.0.0.1:8771 --seconds 60 --output replay-profile.json

### Compare stereo methods

Replay the same inputs through both matchers with one right-hand fit per frame. Add `--mesh` for the registered mesh vertices and faces. JSONL output paths must be new.

    .venv-track/bin/python track.py --replay recordings/right-hand-open.stereo --stereo both --mesh --output comparison.jsonl

The classical backend uses OpenCV StereoSGBM. With the optimized WiLoR path it reads both original luma planes directly. It searches the full overlapping positive-disparity interval at coarse resolution and refines the hand region on a calibrated grid. The default classical target is 128 pixels across the hand. Smaller hands retain native sampling, and `--stereo-hand-pixels 0` uses native sampling for every hand. The neural backend uses FoundationStereo ViT-L on the rectified whole-hand crop. Both verify left/right disparity consistency.

On Apple silicon, WiLoR's original detector uses Core ML on the CPU and Neural Engine. WiLoR runs on the GPU with resident weights in unified memory. It keeps individual image patches in the central hand region and pools outer patches inside the image transformer. The detector and regressor read shared image buffers. For classical stereo the tracker maps each detection to a discrete crop. It can start articulation on a new frame using the previous crop as a guess. The current frame's detector must select that exact crop before the result can be used. A miss triggers computation at the crop selected by the current detector. Small, poorly lit, edge-truncated or low-confidence hands use the continuous crop and the full transformer grid. Dense stereo and six-DOF registration use only the current pair. For comparison, `CAMTELEOP_WILOR_FULL_GRID=1` restores individual transformer patches throughout the image and `--exact-hand-crop` uses continuous detector coordinates. If the final mesh extends beyond that region, the tracker recomputes stereo on the required crop. Diagnostic JPEGs are rendered when requested.

A visible-surface depth buffer associates disparity samples with the predicted mesh. A shared filter checks stereo overlap and depth consistency within and across the visible digits. Per-method JSON includes rejection counts in `disparity_quality`. WiLoR drives MANO skinning from the current joint rotations and shape. Each surviving stereo pixel pairs a triangulated 3D point with a point on that palm-local surface. Robust weighted rigid alignment fits three translations and three rotations in millimeters. The monocular pose seeds the fit and resolves unobservable axes on degenerate clouds. Every nonempty filtered cloud returns a placement, including weak fits. A coherent background match can therefore produce an incorrect placement.

All output positions use **millimeters in the native wide-camera frame**, with x right, y down, z forward. The palm center is the mean of the wrist and four non-thumb MCP joints. `orientation` is a rotation matrix whose columns are the little-to-index direction, the orthogonalized wrist-to-knuckles direction, and their right-handed cross product. `model_rotation` rotates this frame's camera-oriented model offsets into the registered pose. A valid fit means a transform was computed. Confidence labels describe geometric support. Diagnostics include the number of measured points, the inlier fraction and the median 3D residual. With an empty cloud the method reports no measured pose, and the optional top-level `held_stereo_pose` identifies the last placement used for display. The timing fields use the clock of the device that measured the stage. `tracking_total` measures Mac processing once the decoded pair is available.

The tracker accepts finite positive disparities anywhere the two rectified images overlap. Very distant hands produce small disparities, making depth increasingly uncertain. Factory stream calibration provides per-frame intrinsics and relative pose. To apply measured lens distortion, pass `--distortion coefficients.json`, containing two OpenCV distortion-coefficient arrays in the original wire eye order. Stereo validity depends on residual vertical misalignment and on both cameras seeing the surface.

### Reproduce the tracking environment

    uv venv --python 3.11 .venv-track
    uv pip install --python .venv-track/bin/python -r requirements-track.txt
    .venv-track/bin/python hand_model.py --setup --model wilor
    FASTFORKS_NONCOMMERCIAL=1 .venv-track/bin/fastforks download foundationstereo-vit-l

The neural stereo checkpoint carries NVIDIA's research-use terms. `auto` selects FAH-L when its required assets are present, otherwise the WiLoR-MLX fallback. Explicit `--skeleton fah-h` selects the high-accuracy reference. For FAH, install the optional dependency, obtain the gated Meta assets and converted MANO model using the upstream instructions, and fetch the model family before running tracking.

    uv pip install --python .venv-track/bin/python -r requirements-fah.txt
    .venv-track/bin/python hand_model.py --setup --model fah-l
    .venv-track/bin/python hand_model.py --setup --model fah-h

FAH-L uses the supported Core ML export when installed and can use MPS without that export. Model setup and terms are documented by [FAH](https://github.com/noahcao/FAH), [WiLoR-MLX](https://github.com/lyonsno/wilor-mlx), and [FoundationStereo](https://github.com/NVlabs/FoundationStereo).

    .venv-track/bin/python -m unittest
    CAMTELEOP_TEST_NEURAL=1 .venv-track/bin/python -m unittest test_stereo_backends

Check residual vertical alignment on a stereo checkerboard recording. Supply the board's count of **inner corners** in each direction.

    .venv-track/bin/python check_rectification.py --replay board.stereo --cols 9 --rows 6

## Proposed robot control timing

Vision would update a shared hand-pose estimate as camera observations become available. Each estimate would carry its capture timestamp. Differential IK would read the latest estimate on an independent, fixed-rate control loop, so variation in frame processing time would not set the robot command cadence. The control rate and behavior when observations become stale are open design choices.
