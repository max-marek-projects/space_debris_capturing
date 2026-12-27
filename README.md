# Space debris capture

DRS stands for **Debris Removal Spacecraft**. The Python model computes joint trajectories and loads for a five-axis manipulator capturing a spent rocket stage.

![Spacecraft and extended manipulator in RViz](docs/images/rviz-spacecraft.png)

## Run the numerical demo

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and GNU Make. From the repository root, run

```bash
uv sync --locked --group dev
make demo
```

The demo samples four stage orientations at 31 time points over 9.5 seconds. It reports peak loads for five independent joints and writes CSV files under `generated/demo/data/system/coords/30x3/`. The telescopic joint reports force in newtons. The rotary joints report torque in newton meters.

The demo runs without ROS, a display or manufacturer catalogs. It illustrates the motion and load calculations. The coarse sampling limits its accuracy for component sizing.

## How the model works

1. The [motion profiles](drs_moveit/drs_moveit/DRS/coords.py) describe positioning, alignment and insertion into the nozzle.
2. The [manipulator](drs_moveit/drs_moveit/DRS/manipulator.py) maps joint coordinates to the end effector pose. Its Jacobian relates joint rates to end effector motion.
3. The [system model](drs_moveit/drs_moveit/DRS/system.py) uses the inertia and Coriolis matrices to estimate joint loads at each sample.
4. The ROS launch files load the robot description, Gazebo world and controllers. They can run independently of the numerical demo.

## Run on Linux

Use Ubuntu 24.04 with [ROS 2 Jazzy Desktop](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) and [Gazebo Harmonic](https://gazebosim.org/docs/harmonic/ros_installation/). The examples assume this repository is checked out at `~/ros2_ws/src/space_debris_capturing`. Run the commands in Bash. You can keep `.venv` active. The Makefile uses Ubuntu's `/usr/bin/colcon` and explicitly selects `/usr/bin/python3` for CMake so that ament can import system packages such as `catkin_pkg`.

Once the ROS apt repository is configured, install the build tools and simulation packages.

```bash
sudo apt update
sudo apt install make build-essential ros-dev-tools ros-jazzy-desktop \
    ros-jazzy-ros-gz ros-jazzy-gz-ros2-control ros-jazzy-ros2-control \
    ros-jazzy-ros2-controllers ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui
```

Start the integrated simulation from the repository root.

```bash
cd ~/ros2_ws/src/space_debris_capturing
make run
```

Gazebo opens the world with the spent stage and spawns the manipulator. RViz displays the robot. The launch file loads the joint state broadcaster and the effort and position controllers. The separate Python trajectory node does not start automatically, so the arm may remain stationary.

The following snapshots show how the arm changes direction after a command is published to a ROS 2 topic. The gray cylinder is the spent stage and the red cylinder is the spacecraft.

| Before the command | After the command |
| --- | --- |
| ![The arm points horizontally toward the nozzle](docs/images/before-command.png) | ![The arm tilts upward relative to the spacecraft](docs/images/after-command.png) |

To check controller state, open a second Bash terminal in the same Linux distribution.

```bash
source ~/ros2_ws/install/setup.bash
ros2 control list_controllers
```

After startup, look for `joint_state_broadcaster`, `effort_controller` and `position_controller` in the `active` state. Press **Ctrl+C** in the launch terminal to stop the simulation before starting another one.

## Run on Windows with WSL 2

Use a [WSL 2 Ubuntu distribution with WSLg](https://learn.microsoft.com/en-us/windows/wsl/tutorials/gui-apps) for Gazebo and RViz. Run the following in **PowerShell** to identify the installed distribution and check that its version is 2.

```powershell
wsl.exe --list --verbose
```

If Ubuntu is missing, install it from an elevated PowerShell window with `wsl.exe --install -d Ubuntu-24.04`. Complete the first launch and create a Linux user. Use the exact distribution name shown by the list command in place of `Ubuntu-24.04` below.

Open Ubuntu with `wsl.exe -d Ubuntu-24.04`. Keep the checkout in the Linux home directory. Install ROS 2 and the dependencies from [Run on Linux](#run-on-linux) **inside Ubuntu** once, then use the same `make run` command there. For subsequent launches you can also run this directly from **PowerShell**.

```powershell
wsl.exe -d Ubuntu-24.04 -- bash -lc 'cd ~/ros2_ws/src/space_debris_capturing && make run'
```

If windows fail to open, check `echo "$DISPLAY"` inside Ubuntu. If it is empty, update WSL with `wsl.exe --update` in PowerShell and reopen Ubuntu. To diagnose graphics driver issues, try `LIBGL_ALWAYS_SOFTWARE=1 make run RVIZ=false` in Bash. Software rendering can be slow.

## Make targets

Run `uv sync --locked --group dev` once before using the Python targets. Set `PYTHON` to use another interpreter with the same dependencies.

Each launch target builds the four DRS packages with `colcon build --symlink-install` and sources ROS and the workspace for that command. The default workspace is two directories above the checkout. Override it with an existing directory, for example `make run ROS_WS="$HOME/ros2_ws"`.

| Command | Result |
| --- | --- |
| `make help` | Show targets and the selected workspace |
| `make demo` | Compute trajectories and loads without ROS |
| `make style` | Check formatting and Ruff rules without ROS |
| `make typecheck` | Run mypy and ty against installed ROS 2 packages |
| `make check` | Run all Python checks and tests with ROS 2 |
| `make test` | Run pytest |
| `make lint` | Check formatting, lint rules and types without editing files |
| `make format` | Format Python files |
| `make lint-fix` | Format code, apply safe Ruff fixes and verify the result |
| `make build` | Build the project without opening a window |
| `make run` | Launch the integrated simulation and RViz |
| `make run RVIZ=false` | Keep the Gazebo GUI and skip RViz |
| `make run CONTROLLERS=false` | Skip loading the controllers |
| `make run LAUNCH_ARGS='x:=1.0 yaw:=0.5'` | Override the initial pose |
| `make gazebo` | Launch the standalone Gazebo example without the integrated controller setup |
| `make launch-args` | List the integrated launch arguments without starting the simulator |

The integrated launch uses `drs_moveit/launch/drs_manipulator_gazebo.launch.py`. Set `WORLD` to a filename in `drs_moveit/worlds/` to select another world. The standalone launch uses `drs_gazebo/launch/drs_gazebo.launch.py`. Both support `RVIZ=false` and additional ROS launch arguments via `LAUNCH_ARGS`.

## Python checks

Run `make style test` with the Python development dependencies alone. For `make check`, install the ROS 2 dependencies described above as well. The [tests](tests/test_model.py) cover rotation matrices, interpolation, mass, transfer function composition, inertia, URDF references, trajectory caching and motor selection. They also compare the position Jacobian against central differences.

The project uses published stubs for pandas, SciPy and setuptools. Both type checkers use the annotations shipped with ROS 2 Jazzy for `rclpy` and `launch_ros`. For packages without a typing marker, mypy uses [local stubs](typings/) covering the APIs used here from `launch`, `geometry_msgs`, `sensor_msgs`, `std_msgs`, `tf2_ros`, `sympy` and `mpl_toolkits`.

`make typecheck` sources `/opt/ros/jazzy/setup.bash` automatically. When running mypy or ty directly, source this file first. [GitHub Actions](.github/workflows/checks.yml) runs the type checks in the ROS job and keeps the numerical tests independent of ROS.

## ROS 2 packages

| Package | Purpose |
| --- | --- |
| `drs_description` | Robot description and meshes |
| `drs_gazebo` | Gazebo simulation and bridge configuration |
| `drs_manipulator` | Reserved package with build metadata only |
| `drs_moveit` | Python model, controller and integrated simulation |

The Python model is available as `from drs_moveit.DRS import DRSSystem`. Public names include `dof` for degrees of freedom, `gain` for transfer function gain, and `inertia` and `efficiency` for gearbox parameters.

## Model data

The full drive selection procedure and the standalone Python controller require a motor catalog or previously computed motor selections. Bearing sizing also requires a bearing catalog. Neither catalog ships with this repository. Use `make demo` to reproduce the numerical calculation up to drive selection.

The motor loader skips the first line of `data/drives.csv` and reads the remaining columns in this order.

```csv
name,power_W,rated_torque_Nm,starting_torque_Nm,speed_rpm,current_A,voltage_V,torque_constant_Nm_per_A,speed_constant_V_per_krpm,motor_constant_Nm_per_sqrt_W,resistance_ohm,inductance_mH,efficiency_percent,inertia_g_cm2
```

The bearing loader reads the following column names from `data/bearings.csv`.

```csv
name,diameter,outside diameter,load capacity
```

All catalog paths are relative to the process working directory. Recompute cached results after changing geometry, masses or timing parameters.

## Compatibility

External Python callers should update imports from `pymath.algorythms` to `pymath.algorithms` and from `gearbox.breaks` to `gearbox.brakes`. The corrected API uses `Polynomial`, `numerator`, `bounds`, `ElectromagneticBrake` and `crossover`. The ROS package names and Make launch targets remain unchanged.

## License and credits

Original code by Maksim Ermoshin is available under the [MIT License](LICENSE). The launch and controller files retain their original author credits, including Addison Sears-Collins. The original BSD-3-Clause notices are preserved in each ROS package as `LICENSE.BSD-3-Clause`. Third-party materials retain their respective terms.
