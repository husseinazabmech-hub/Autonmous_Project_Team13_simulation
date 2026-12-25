MCT443 UGV - Gazebo environments

Contents
  worlds/task1_environment.sdf - track without obstacles
  worlds/task2_environment.sdf - same track with two obstacles

Open on a machine with Gazebo Sim installed (validated using Harmonic):
  1. Extract this ZIP.
  2. Open a Linux/Ubuntu terminal in ugv_environment/worlds.
  3. Validate and open Task 1:
       gz sdf -k task1_environment.sdf
       GZ_PARTITION=course_edit gz sim task1_environment.sdf
  4. Close that world before opening Task 2:
       gz sdf -k task2_environment.sdf
       GZ_PARTITION=course_edit gz sim task2_environment.sdf

These worlds use built-in shapes and materials. No external meshes, textures,
absolute file paths or downloads are required. The robot is supplied separately;
these files contain the environments only. Gazebo Sim must be installed locally.

Coordinates and agreed modeling choices
  Units: metres. Travel direction: positive X. Left: positive Y. Up: positive Z.
  Track: X=-5 to X=+5. Nose of robot aligned to start at X=-5.
  Start: green strip, centre X=-5. Finish: red strip, centre X=+5.
  Each lane has 0.400 m clear width between tape edges.
  Three longitudinal black strips, each 10 m long and 0.019 m wide.
  Strip centre Y coordinates: +0.419, 0, -0.419.
  Lane centre Y coordinates: left +0.2095, right -0.2095.
  Visible beige floor width including tape: 0.857 m.
  Floor collision is an infinite plane; its visible patch is 10 x 0.857 m.
  Tape and coloured start/finish strips are visual-only markings.

Task 2 obstacles
  Each box is 0.200 m long x 0.400 m wide x 0.200 m tall.
  Right box centre: (-0.9, -0.2095, 0.1).
  Left box centre:  ( 3.1,  0.2095, 0.1).
  Distances 4 m and 8 m from start are interpreted as nearest-face distances.
  Boxes are static and have collision geometry.

Tape width, obstacle dimensions, coloured start/finish markings and the
nearest-face interpretation are the team's selected modeling choices; verify
the physical competition setup with the TA before treating them as official.

Both saved SDF files passed `gz sdf -k` before packaging.
