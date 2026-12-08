<div align="center">

<img src="assets/logo.png" alt="Universidad de Dagupan logo" width="120">

# CAMPUS ID

**Local facial recognition for the Universidad de Dagupan**

No server • No cloud • No internet needed while running

</div>

---

## Features

| | Screen | What you can do |
|:-:|---|---|
| <img src="assets/add_face.svg" width="40" alt=""> | **Add New Face** | Register a student from the front, left and right. |
| <img src="assets/identify.svg" width="40" alt=""> | **Identify Face** | See a registered student's photo, name and School ID. |
| <img src="assets/manage.svg" width="40" alt=""> | **Manage Students** | Search, view, edit and delete records. |

## Quick start

You need **Python 3.10 or newer**, a **webcam**, **Git** and **Git LFS**.

```bash
git lfs install
git clone https://github.com/pagalkryztian-source/Facial-Recognition-System.git
cd Facial-Recognition-System

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
pip uninstall -y opencv-python
pip install --force-reinstall --no-deps opencv-python-headless

python main.py
```

Next time, just activate `.venv` and run `python main.py`.

<details>
<summary><b>Installation problems?</b></summary>

- **Kali, Debian, Ubuntu:** `sudo apt install -y python3-venv python3-dev build-essential libxcb-cursor0 libxcb-xinerama0 libgl1`
- **Windows:** `insightface` may need Microsoft C++ Build Tools.
- **No sound:** check your output device. Instructions also appear on screen.
- **Missing models:** download [buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip) and copy `det_10g.onnx` and `w600k_r50.onnx` into `models/buffalo_l/`.

</details>

## How to use

**Register a student**
1. Choose **Add New Face** and follow the prompts: front, left, then right.
2. Keep one face inside the oval, in good light, and hold still.
3. Enter the full name and the 9-digit School ID (dashes are added for you).

**Identify a student**

Choose **Identify Face** and look at the camera.

```mermaid
flowchart LR
    A[Camera] --> B{One clear face?}
    B -->|No| A
    B -->|Yes| C{Confident match?}
    C -->|Yes| D[Identity verified]
    C -->|No| E[Not identified]
```

## Accuracy

The app would rather name **nobody** than name the **wrong person**. It requires several agreeing frames and a clear lead over the next closest student.

No face recognition system is 100% accurate. The thresholds were checked on only 11 identities, so test them with your own camera and students.

## Limitations

- A photo may fool it, because there is no live-person check.
- Clear glasses, caps and hair over the forehead are not detected.
- Twins and look-alikes may show as uncertain.
- Names accept letters and spaces only.

## Your data

Face data and photos are encrypted, but names and School IDs are not. The key is stored beside the database, so protect the whole folder and back up `campus_id.db` and `campus_id.key` together. Get each person's consent before registering them.

## For developers

| Path | Contents |
|---|---|
| `config.py` | Settings and thresholds |
| `ui/` | Screens and design |
| `recognition/` | Camera, matching and search index |
| `database/` | Encrypted SQLite storage |
| `audio/` | Voice lines |
| `tests/` | Automated tests |

Run the tests with `python -m pytest`. They can take several minutes.

## Credits

Face models by [InsightFace](https://github.com/deepinsight/insightface), whose pretrained models are for **non-commercial research use only**.
