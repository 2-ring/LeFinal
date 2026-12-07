# robot/sensing/ — cameras and geometry

Stand-camera model (pixel → 3D on a plane), its calibration against the arm (red-tape marker), and SO-101 forward kinematics.

Runs on the laptop. Interface: `CameraModel.load().pixel_to_plane(u, v, z)`, `fk(joints_rad)`, `python -m lefinal_robot.robot.sensing.stand_calibration collect|fit|check`.
