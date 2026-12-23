# RevoBench

**English** | [简体中文](README.zh-CN.md)

[Project website](https://braincotech.github.io/revobench-web/) · [Demos](https://braincotech.github.io/revobench-web/#scenes) · [25 task videos at 1.5×](docs/TASK_VIDEOS.md) · [Release roadmap](#release-roadmap)

**RevoBench is a benchmark for tactile dexterity and bimanual manipulation in embodied AI.** During a delicate grasp, a robot’s fingers often block the camera’s view of the contact points. RevoBench explores how robots can combine vision and touch to coordinate both hands and adjust their grip as they move.

This repository contains an interactive viewer built on Isaac Sim. Run `revobench visualize` on Ubuntu to control RevoTron’s arms and fingers with your mouse or run a built-in skill. Watch the motion from the head and wrist cameras, then switch to the tactile panel to see where the fingertips make contact and how pressure shifts across the fingers and palms.

We’re adding new scenes and skills. Browse the [task catalog](https://braincotech.github.io/revobench-web/#tasks) for the latest demos.

[![RevoTron holding a cube in its right hand, with fingertip and palm readings on the right and motion controls below](docs/images/cube-reorient.png)](docs/images/cube-reorient.png)

The top of the **Tactile** panel shows marker displacement and contact depth at each fingertip. The two maps below show the responses of the piezoresistive sensors on each hand.

| Camera views | Fingertip contact | Interactive skills |
| :---: | :---: | :---: |
| [![Head and wrist camera views as the robot lifts a carton](docs/images/lift-carton.png)](docs/images/lift-carton.png) | [![Thumb and index finger contact depth as the robot aligns a memory module](docs/images/install-dimm-power-on.png)](docs/images/install-dimm-power-on.png) | [![The robot typing RevoBench! on a keyboard with the text appearing on the monitor](docs/images/type-text.png)](docs/images/type-text.png) |
| See all three camera feeds at once. | Compare contact depth across fingers. | Change skill inputs and watch the robot respond. |

## Quick start

New to Isaac Sim? Start with [Ubuntu setup](#ubuntu-setup). If you already have Isaac Sim 5.1 and Isaac Lab 2.3.2, activate your Python 3.11 environment and run these commands from the repository root.

```bash
python -m pip install -e .
revobench visualize
```

The installer fetches a pinned revision of RevoSim from GitHub. The scenes, textures, and policy weights are included in this repository. You don’t need access to the upstream policy repositories.

The viewer opens `install_dimm_power_on` by default. Every bundled scene has interactive skills. Pick a scene from the alphabetical **Scene** menu or use the command line to list scene IDs and open one directly.

```bash
revobench visualize --list
revobench visualize --task cube_reorient
revobench visualize --task pen_spin
```

The viewer supports interactive visualization only. The [rendered task videos](docs/TASK_VIDEOS.md) are available separately on GitHub Releases. Data recording, trajectory datasets and evaluation tools are outside the scope of the viewer.

## Mouse controls

In **Direct Control** below the **Viewport**, select **L** or **R**. The right hand is selected by default. Drag an axis or finger button to the left to decrease its value or to the right to increase it. Release to hold the pose. For a single step, click the left or right half of the button.

| Control | Motion | Step per click |
| --- | --- | --- |
| X, Y, Z | Move the base of the palm along a world axis | 2 mm |
| Rx, Ry, Rz | Rotate about a world axis through the base of the palm | 1° |
| Thumb, Index, Middle, Ring, Little | Extend or flex one finger by moving its MCP, PIP, and DIP joints together | 2° per joint |

The viewer checks the robot’s link meshes along the drag path. If a motion would cause a new self-collision or exceed the arm’s reach, the control bar shows **Limit** and the robot holds the last valid pose.

Scene objects stay fixed during manual control and do not block hand motion. Use **Skills** to grasp and move objects. **Reset** stops the active skill and restores the initial pose. Switching scenes also clears manual adjustments.

## Skills

Choose an action under **Skills** below the **Viewport**. For multi-step skills, the next button becomes available when the previous step succeeds. The robot holds its pose between steps. You can take over with the mouse or use **Reset** to restore the scene and retry.

| Scene | Controls | What the robot does |
| --- | --- | --- |
| Cube · Single Hand | Scramble → Solve | Reorients the cube in the right palm and turns individual layers to solve it while both arms move naturally. |
| Double Dice Reorient | Left, Right → Turn | Rotates each die to the selected face and checks which face is on top. |
| Type Text | Text field → Type | Types with both hands. Each keystroke appears on the simulated monitor. |
| Coffee Handle Turn | Turn Handle → Return Handle | Grips the handle with the right hand, turns it about 30°, then turns it back and releases it. |
| DJ Turntable | DJ Set | Scratches the record with the left hand and taps four drum pads with the right. |
| Lift Pot Lid | Lift Lid → Lower Lid | Lifts the lid with the right hand and places it back on the pot. |
| Install DIMM Power On | Install DIMM → Power On | Seats a memory module with both hands, then presses the power button with the right index finger. The lights and fans turn on. |
| Lift Carton | Refresh Target, Move Carton | Carries the carton to the target with both hands. Refresh the target to change its position and orientation. |
| Stack Blocks | Stack Cube → Add Cylinder | Stacks a cube, then places a cylinder on top. |
| Pull Jenga Block | Probe → Extract → Stack | Tests blocks with the right index finger. The left hand pulls out the loose block and stands it on end on top of the tower. |
| Hammer | Pick Up Hammer → Drive Nail | Grips the hammer, lines up the head and drives the nail into the block. |
| Fasten Screw | Pick Up → Fasten → Dock | Lifts the driver, presses the switch to seat the screw, then returns the driver to its stand. |
| Fold Glasses | Fold Temples → Lift & Place | Folds both temples with the index fingers, lifts the frame and sets it down. |
| Folder Store Pen | Lift Pen → Open → Store Pen → Close | Holds the pen in the right hand while the left opens the folder, then stores the pen and closes the cover. |
| Real2Sim Desk Tidy | Clear Paper → Dock Phone → Hang Headphones | Drops two paper balls into the bin, docks the phone and hangs the headphones on their stand. |
| Solve Burr Puzzle | Brace → Pull Key → Park Key → Lift Post | Braces the frame, extracts the horizontal key and vertical locking post, and parks each in its tray slot. The sequence ends after disassembly. |
| SOP Lab Pipetting | Pick Up → Press → Dock | Lifts an empty tool, presses and releases its spring-loaded button, then returns it to the stand. No fluid is simulated. |
| Swap DSLR Lens | Remove 50mm → Mount 85mm | Braces the camera, twists the 50 mm lens free and parks it, then fits and turns the 85 mm lens into place. |
| Wooden Labyrinth | Lift Board → Guide Marble → Set Down | Tilts the board with both hands to guide the marble to the goal, then lowers the board onto the table. |
| Power Drill | Pick Up Drill → Align → Put Back | Holds the drill bit above the board, then returns the drill to the table and releases it. |
| Cup Hang | Hang Cup | Lifts the cup, turns its opening toward the rack and lets go once the rack supports it. |
| Lift Bucket | Carry Bucket | Raises the hinged handle, carries the bucket and sets it down upright. |
| Insert Peg | Insert Peg | Picks up the square peg, turns it a quarter turn and slides it into the socket. |
| Insert Pipette | Insert Pipette | Lifts the pipette from its cradle, turns it upright and holds the tip inside the glass vessel. |
| Kitchen | Move Potato → Move Meat 1 → Move Meat 2 | Transfers a potato and two pieces of meat from the pan to a bowl. |
| Lift Kettle Lid | Lift Lid → Lower Lid | Lifts the kettle lid, lowers it, and lets go. |
| Open Stapler | Open → Close | Opens and closes the stapler. |
| Carry Dutch Oven | Carry Pot | Grasps both handles and moves the pot forward and to the right. |
| Rotate Knob | Turn Knob | Turns the knob and lets the spring return it to its starting position. |
| Plug Charger | Plug In | Aligns the plug with the socket and inserts it with the left hand. |
| Insert Pen | Insert Pen | Picks up a pen and places it in the pen holder. |
| Pen Spin | Grasp & Start, Forward, Reverse, Stop | Starts spinning the pen in the right hand, changes direction, and brakes. |

## Cameras and touch

The main viewport keeps a wide view of the scene. Switching tabs changes only the panel on the right.

- **Cameras** shows the head and both wrist camera feeds together.
- **Tactile** combines optical tactile sensing at all ten fingertips with piezoresistive sensing across both hands.
  - **Fingertips.** Select a tile to inspect the peak contact depth for that finger. Yellow lines show marker displacement at 4× magnification. The depth scale spans 0–4 mm. The peak readout shows the measured value.
    Contact can be carried by the finger bases or palm, so a stable grasp may have zero fingertip depth. Depth and Marker describe only the fingertip pads.
  - **Hands.** The dots map sensing points on the fingertips, finger pads, sides of the fingers, and palms. Both hands use the same scale and an open-hand reference pose. Cyan indicates no response. Stronger responses progress through yellow to red.
  - **Sample.** Click a dot or drag the slider to select a RevoSim sample (0–518). A ring marks the selected point. The label identifies its region and RevoBench **MT** channel (0–450). Hover over **MT** to compare channel readings, open-hand coordinates, and peak values for both hands. Spatial diffusion can produce values above 1. Do not interpret these readings as newtons or pascals.

**Tactile Target** selects the contact target for each hand. RevoSim MT pressure is unitless and is shown independently from any task controller's normal contact loads.

The viewer uses the current poses of the finger segments and the target to compute tactile feedback with RevoSim MT’s TacMap, HydroShear, and WarpSDF. Switching scenes or opening the tactile panel for the first time may take a moment.

## Ubuntu setup

The reference setup uses Ubuntu 22.04 or 24.04, an RTX 5090, Python 3.11, Isaac Sim 5.1, and Isaac Lab 2.3.2. Use an Ubuntu desktop session with an NVIDIA GPU. Follow the [Isaac Sim installation guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) to set up the driver, then run the following commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab rev-parse HEAD | grep -qx 37ddf626871758333d6ed89cf64ad702aef127d0 && \
  python -m pip install -e ../IsaacLab/source/isaaclab
```

Return to [Quick start](#quick-start) to install and launch the viewer. Direct dependencies are pinned in [pyproject.toml](pyproject.toml), including RevoSim at [c862db2](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5).

You can verify the bundled assets with Python 3.11 alone, without launching Isaac Sim.

```bash
python tools/asset_sources.py check
```

## License and assets

The original RevoBench code is licensed under [Apache-2.0](LICENSE). Third-party models, calibration files, textures, and policies retain their own terms. PartNet-Mobility and ManiTwin restrict commercial use. Before using or redistributing the assets, review the [NOTICE](NOTICE) and [asset catalog (in Chinese)](docs/ASSET_CATALOG.md) for pinned versions, download sources, and permissions that still require confirmation.

## Release Roadmap

### Now · Simulation environments and interactive viewer

Run `revobench visualize` to explore the environments. Control the arms and fingers with your mouse or run a built-in policy from **Skills** where available. Follow the camera feeds and tactile feedback in the same interface.

### Next · Sample data and more task environments

We’ll release sample data for more tasks, including robot trajectories. We’ll also refine contact parameters and initial object layouts as we open more environments for policy fine-tuning.

### Planned · Success criteria and evaluation data

We’ll publish success criteria for each task, followed by evaluation data for baseline policies. We’ll include policy inputs and evaluation settings so you can compare results under the same conditions.

Follow the [project roadmap](https://braincotech.github.io/revobench-web/#roadmap) for updates.
