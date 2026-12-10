# R8 Holdout-2 Changes

Recorded before the freeze (P8-5: a fallback is used only when the Pi cannot build or run the primary configuration).

- substitute C06: the primary `yolo11n-seg.pt` 640 px 2400 MHz fp32 cannot run in the measurement harness. Its segmentation head returns a tuple, and `ImageTask.postprocess` passes it to `ultralytics non_max_suppression`, which raises `AttributeError: 'tuple' object has no attribute 'shape'` (Task 16 timing run, 2026-12-07T01:48, rc 1 on both attempts). The pre-registered fallback is `yolov8m.pt` 512 px 2000 MHz fp32 (`SUBSTITUTES["C06"]`). It was timed on 2026-12-07 at 04:05 (`r8/timing/r8_d1/images_subs`). `src/` is not patched (plan Task 2).
