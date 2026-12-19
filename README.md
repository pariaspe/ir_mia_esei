# Intelligent Robotics I: practical material (UVigo)

Practical material for *Intelligent Robotics I*, an inter-university master's course (UDC / USC / UVigo, 2026/27).
The notebooks are published on GitHub Pages and run in the browser, so students don't need to install anything.
The sessions use [Unibotics](https://unibotics.org), which runs [JdeRobot RoboticsAcademy](https://jderobot.github.io/RoboticsAcademy/).

## Contents
| Folder | What it holds |
|---|---|
| `notebooks/` | The [marimo](https://marimo.io) notebooks used in class, with their images in `notebooks/public/` and slide layouts in `notebooks/layouts/` |
| `unibotics/` | Python files (solutions and templates) to paste into the Unibotics editor |
| `site/` | The home page template and the script that builds the website |
| `docs/` | The course plan, milestones, evaluation and exercise pool |

### Notebooks
| Notebook | Content |
|---|---|
| `s1_follow_line.py` | Session 1: a guided Follow Line, from the camera image to a P controller, with a small 2D simulator to try how speed affects stability |
| `s2_architecture.py` | Session 2: reactive, deliberative and hybrid architectures compared on a toy grid world, finite state machines and the FSM template, and how to write the architecture proposal |
| `s3_implementation.py` | Session 3: building and debugging the robot one state at a time, experiments on a toy corridor that show why one run is not enough, the final delivery (report template, video, must/should/could lists) and the schedule of the 1:1 meetings |
| `s4_demos.py` | Session 4: how the live demos work and their schedule (about 15 min per pair), what to do while waiting, and the final delivery checklist |
<!-- | `00_cv_demo.py` | OpenCV basics: colour spaces, blur, threshold, colour segmentation |
| `00_pid_demo.py` | Robot model, control loop, interactive P / PD / PID, visual servoing | -->

## Running the notebooks
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/marimo edit notebooks/s1_follow_line.py
```

If you have [uv](https://docs.astral.sh/uv/), you can skip the venv, because each notebook declares its own dependencies:
```bash
uvx marimo edit --sandbox notebooks/s1_follow_line.py
```

To show a notebook as an app, use `marimo run` instead of `marimo edit`. The slide view is in the notebook menu.

## Website
`.github/workflows/pages.yml` builds and publishes the site every time you push to `main`.
To build it locally:
```bash
.venv/bin/pip install -r requirements.txt && .venv/bin/python -m playwright install chromium
.venv/bin/python site/build.py
python3 -m http.server --directory _site    # open http://localhost:8000
```
To publish a new notebook, add it to `NOTEBOOKS` in `site/build.py`.
A notebook with a slides layout gets two pages, one with the slides and one with the vertical notebook.

## License
© 2026 Pedro Arias. This repository uses two licenses:
- **Code** (`unibotics/`, `site/`, the slides theme and the code in the notebooks): [MIT](LICENSE).
- **Content** (the text, slides, templates and images in the notebooks and `docs/`): [CC BY 4.0](LICENSE-CONTENT).
  You can reuse and adapt it if you give credit, for example: "Intelligent Robotics I: practical material, Pedro Arias (UVigo), CC BY 4.0".

**Not covered by these licenses:** the Universidade de Vigo logo (`notebooks/public/uvigo_logo.png`, also embedded in `notebooks/theme/slides-theme.css`).
It belongs to the university and comes from its [corporate identity page](https://www.uvigo.gal/es/universidad/comunicacion/identidad-corporativa).

All other images are the author's own work. Two of them are captures of Unibotics / RoboticsAcademy (`ir1-unibotics.png`, `follow_line_camera.png`):
the logo, exercise thumbnails and simulated scenes shown in them belong to their respective owners.
