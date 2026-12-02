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

Each pair includes `pitchDeg`, rear-camera elevation above the horizon in degrees, for either landscape orientation. Level is 0, straight up is +90, straight down is -90. Core Motion fuses gyro and accelerometer data. The same sample supplies `gravityCamera`, the downward unit vector in native wide-camera axes. `motionOffsetMs` gives the sample time minus the exposure time on the host clock. All three fields are null when the nearest sample is more than 50 ms away.

## Wide-camera right-hand tracking

Use the tracking environment in this directory. With the camera receiver already streaming, this starts the unified hand view. Install its browser dependencies once with `npm ci --prefix playground`. The tracker can also open the phone directly when the camera viewer is closed.

    .venv-track/bin/python track.py --live --stereo classical --preview-port 8767

Open [CamTeleop](http://127.0.0.1:8767/) for the rendered hand. The mirrored wide-camera inset overlays the detected skeleton in yellow, the selected registered skeleton in green, and the estimated palm depth. Enable **Show stereo disparity** under **Tuning** to inspect the filtered disparity crop. The terminal shows the current fit's mean 3D surface-to-stereo residual, the phone–Mac USB probe round trip, capture-to-pose latency, and tracking warnings. A dash indicates an unavailable measurement. The latest machine-readable result is available at http://127.0.0.1:8767/pose.json. Without a right-hand detection the result reports `no_right_hand`. Live mode processes the newest decoded pair and replay processes every saved pair.

### Calibrate the workspace

Click **Calibrate** or press **C**. Keep the phone mounted while the camera fills the workspace.

1. Center your hand flat, palm down, and press **Space** to capture the workspace origin and palm normal.
2. Move forward and press **Space** again. The displacement sets **+Y** and the palm-down normal sets **−Z** after projection perpendicular to forward. Calibration completes immediately and returns to the workspace.

**Capture pose** also works by click or tap. **Back to workspace** or **Esc** cancels and restores any previous calibration for this camera session.

Each exposure's synchronized Core Motion sample compensates for changes in phone tilt. The transform assumes a stationary baseline midpoint and camera heading. Recalibrate after translating or turning the mount. Older recordings and phone builds carrying only `pitchDeg` use upright landscape image axes for tilt changes.

After success, `/pose.json` and the tracker JSONL contain a row-major homogeneous `T_workspace_from_camera_mm`. It maps native wide-camera points into the calibrated frame. Each valid stereo method publishes its transformed `palm_mm`, `joints_mm`, `orientation`, and optional `vertices_mm` under `workspace`. The calibration status reports the signed `pitch_deg`, its `pitch_source` (`phone` or `stroke`), and the independent sensor reading `phone_pitch_deg`. The playground also uses these axes and shows the origin. A frame missing fresh motion data omits the calibrated transform and pose. Calibration belongs to the running tracker and resets on a camera disconnect, rig change, or capture-clock restart.

### Floating hand playground

Install the browser dependencies once from this directory, then start the tracking preview.

    npm ci --prefix playground
    .venv-track/bin/python track.py --live --stereo classical --preview-port 8767

Open [Hand playground](http://127.0.0.1:8767/playground) in Chrome. Hold your right hand in view of both cameras. The camera frames the hand on acquisition and looks back toward the lens before calibration. The calibrated view uses workspace +Z up. Drag to orbit, scroll to zoom, and use **Reset view** to frame the current hand again.

The playground receives fitted vertices over a persistent binary stream. Each connection receives the triangle indices once and receives them again if topology changes. For each detected hand, the browser writes its current articulated surface directly to MuJoCo mocap positions in meters and calls `mj_forward`. The renderer draws the resulting flex surface. The separate tabletop simulation advances under gravity. A supported stereo fit drives contact points sampled from the hand surface so you can push the blocks. Weak stereo fits stay visible. While the hand remains detected, an empty cloud keeps the last stereo placement and updates the fingers. Before the first measurement, the playground shows the articulation at a labeled 400 mm display anchor. Losing the hand clears that anchor history. The playground also works with the replay preview and obtains the mesh independently of the `--mesh` JSONL option. With `--stereo both`, it prefers a supported fit and breaks ties in favor of classical stereo.

### Tune hand-pose smoothing

The **Tuning** dropdown contains two One Euro filter sliders shared by palm position, palm rotation, and every finger joint. Lower **Minimum cutoff** for a steadier hold, or raise it for a quicker response to small movements. Raise **Speed response** to follow fast motion more closely. The cutoff spans 0.01–240 Hz and speed response spans 0–600, with logarithmic spacing and a separate zero setting for fixed-cutoff smoothing. The starting values are 0.5 Hz and 2.3. The speed term treats a 10 cm/s translation and a 1 rad/s rotation equally. Each joint uses its own measured speed. Sustained motion in one direction increases the filter response. **Filter hand pose** toggles raw comparison and **Reset tuning** restores the starting values. Changes take effect on the next capture and last for the tracker session.

The tracker updates once per accepted camera frame using its capture timestamp. It interpolates angular corrections on SO(3) and applies the filtered finger rotations through the hand's kinematic chain and skin weights. Weak stereo gets less weight in the palm update. During empty stereo frames the last measured palm placement can be held while the current finger pose continues to update. A lost hand, rig change, or capture discontinuity clears filter history. The selected output lives in `pose_estimate` in `/pose.json` and JSONL. Per-method fits retain their raw measurements.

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

The original per-method positions use **millimeters in the native wide-camera frame**, with x right, y down, z forward. The palm center is the mean of the wrist and four non-thumb MCP joints. `orientation` is a rotation matrix whose columns are the little-to-index direction, the orthogonalized wrist-to-knuckles direction, and their right-handed cross product. `model_rotation` rotates this frame's camera-oriented model offsets into the registered pose. A valid fit means a transform was computed. Confidence labels describe geometric support. Diagnostics include the number of measured points, the inlier fraction and the median 3D residual. With an empty cloud the method reports no measured pose, and the optional top-level `held_stereo_pose` identifies the last placement used for display. The timing fields use the clock of the device that measured the stage. `tracking_total` measures Mac processing once the decoded pair is available.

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

## Simulated robot arm

Switch between **Hand** and **Robot arm** using the tabs at the top of the [playground](http://127.0.0.1:8767/playground). The [robot-arm link](http://127.0.0.1:8767/playground/arm) opens the same workspace with the arm selected. The default camera looks from behind the Panda base toward the table. Workspace +Y moves forward toward the table, +X moves to the robot’s right, and +Z moves up. **Reset view** restores this viewpoint after orbiting. In the calibrated workspace, the captured hand origin maps to the Panda’s home tool position. A flat palm pointing forward maps to its home orientation. Reacquiring the same hand pose restores the same target. Before calibration the arm follows motion relative to the first fresh stereo pose. The larger axes show the target and the smaller axes show the tool. Select **Test reach** to tune a repeatable position-and-orientation step without a hand. **Reset arm** repeats it from home.

The table holds four 56 mm cubes. Position the fingers around a cube, then click **Close gripper** or press **G** to grasp it. Open the gripper to release it. You can also drag a cube with a mouse or touch and release it to drop. Drag empty space to orbit. **Reset blocks** restores the starting arrangement. Both tabs share the block positions and velocities. Each view retains its own camera angle.

The **Hand position gain** slider scales palm translation in both views. Its default of **1.8×** maps 10 cm of palm travel to 18 cm of target travel. Under the arm controls, **Hand rotation gain** independently scales wrist rotation. Its default of **1.5×** maps a 20° wrist turn to a 30° tool-target turn. **Reset tuning** restores both defaults.

The controller minimizes squared tool-velocity error plus `λ² ‖q̇‖² − C ∇w(q)·q̇`, with Yoshikawa manipulability `w = √det(JJᵀ)` computed from the tool Jacobian in meters and radians. The rotation weight scales both sides of the angular tracking residual. Joint velocity and next-step position limits are enforced in the solve. **Prioritize tracking** first solves the damped tracking problem, then increases manipulability along joint motions that preserve the achieved twist. Turn it off to use the weighted objective directly. Set **Manipulability weight C** to zero for the damped baseline.

All controller tuning is local to the tab. The IK commands the seven arm joints. MuJoCo steps the rigid-body dynamics at 2 ms, including gravity, link inertia, joint damping, collisions, and the stock position actuators’ torque limits. The IK bounds the requested joint speeds and accelerations. Every fresh fit updates the target. Velocity extrapolation requires two consecutive well-supported fits. Brief misses keep the target. When tracking times out, the servos brake and hold the current joint positions while physics continues.

The default controller runs at 100 Hz with position and orientation gains of 16 and 15 s⁻¹, angular residual scale 0.25 m/rad, damping 0.035, manipulability weight 0.015, velocity feedforward 0.60, and a 1.9 rad/s joint speed ceiling. In three unloaded simulated reaches from home, these settings settled within 2 mm and 1° in 0.43 s on average, compared with 0.74 s using the previous slider defaults on the same Panda. A 25 Hz moving-target sweep averaged 18 mm of position error, down from 48 mm. On a short recorded hand hold the simulated tool moved slightly more, with 1.49 mm RMS displacement about its mean versus 1.16 mm.

The [Panda MJCF](playground/panda/panda.xml) adds a floor, table, four free blocks and a tool-center site between the fingertips to the [MuJoCo Menagerie model](https://github.com/google-deepmind/mujoco_menagerie/tree/f3b6013629c7b94f8ee93fd977b161fa8350f9bc/franka_emika_panda). The bundled MJB includes the original visual and collision meshes and is compiled for the pinned MuJoCo WASM version. Rebuild it with `node playground/panda/build.mjs /path/to/franka_emika_panda/assets` when upgrading MuJoCo. The [model license](playground/panda/LICENSE) is included.
