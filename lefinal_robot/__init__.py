"""One interface to the SO-101 through RUA, driven by Astra or the VLA, plus the data pipeline.

robot.Robot          station bring-up, observations, lease, recording, safe park
controllers          AstraController (code via RUA tools) and VLAController (MolmoAct2 → stream_joints)
runlog / recorder    everything a run did, on one clock
data.clean/label/export   raw run → 30 Hz motion → sub-goal segments → LeRobot dataset
"""
