# policies/vlm/tools/ — Astra's extra tools

locate: a pixel in the stand image + height above the table → robot-frame point (calibrated stand camera), returned with the pixel marked on the image.

Runs on the laptop. Interface: `SPEC` (the tool schema) and `await locate(station, camera_model, seen_size, call)`.
