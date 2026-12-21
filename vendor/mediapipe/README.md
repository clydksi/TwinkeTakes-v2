# MediaPipe face detection (vendored)

Used by the "Face fun" filters in the camera. Everything runs on the visitor's device.

- `vision_bundle.mjs`, `wasm/vision_wasm_internal.js`, `wasm/vision_wasm_internal.wasm`:
  `@mediapipe/tasks-vision` 1.5.0 from npm (Apache-2.0, see `LICENSE` and `NOTICE`).
  The source-map comment was removed from `vision_bundle.mjs`; nothing else was changed.
- `blaze_face_short_range.tflite`: the MediaPipe BlazeFace short-range face detector model,
  from storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/.

Loaded only when someone picks a face filter.
