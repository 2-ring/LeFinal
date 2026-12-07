# policies/ — who acts

Controllers that make bounded attempts at a goal through a Robot session: vlm/ (Astra writing code via RUA tools) and vla/ (MolmoAct2 streaming joints).

Run on the laptop (the VLA's model runs on Oscar via learning/serve). Interface (controller.py): `await controller.attempt(session, goal, max_seconds) -> AttemptResult`.

Controllers act and report; judging is separate (autotune.loop.attempt calls the verifier).
