A planar two-link robotic arm control simulation project connecting robot modeling, parameter identification, control algorithms, and experimental evaluation to compare PD and MPC trajectory-tracking performance under parameter variations, noise, control delays, and external disturbances.

Main components:

* **Robot Structure Definition** (`models/two_link.xml`): Defines the joints, links, inertial/mass properties, and actuators of the MuJoCo robotic arm.
* **Physics Modeling and Parameter Identification** (`robotlab/dynamics.py`, `robotlab/identify.py`): Implements forward kinematics, forward and inverse dynamics, and numerical integration; collects simulation data to learn dynamics parameters and validate the model.
* **Control Algorithms** (`robotlab/controllers.py`): Generates reference trajectories and computes joint torques using PD control or locally linearized MPC to track the target motion.
* **Robot Interfaces** (`robotlab/interfaces.py`): Provides unified `read()` and `step()` interfaces to read states and advance the simulation, supporting both the analytical simulator `AnalyticalRobot` and the MuJoCo simulator `MujocoRobot`.
* **Experiment Runner** (`robotlab/run.py`): Orchestrates the closed-loop control pipeline, injects parameter variations, noise, delays, and external forces, enforces software safety checks, and logs experimental data.
* **Evaluation and Visualization** (`robotlab/run.py`, `robotlab/plot.py`, `robotlab/replay.py`): Computes tracking error, control computation time, and torque metrics, plots results, and replays robotic arm motion.

Overall pipeline: Define robotic arm → Build and identify dynamics model → Compute control torques → Run simulation and disturbance experiments → Evaluate and replay.