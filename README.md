# CAMPUS ID

Standalone, fully local facial recognition for the Universidad de Dagupan. Three screens:
**ADD NEW FACE**, **IDENTIFY FACE** and **MANAGE STUDENTS**.
No server, no cloud, no network access at run time.

## Install

Python 3.10+ is required (tested on 3.12; the dependency wheels also exist for 3.14).

```bash
cd CAMPUS-ID
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip uninstall -y opencv-python     # insightface pulls this in; it breaks PySide6's window plugin
pip install --force-reinstall --no-deps opencv-python-headless
```

Platform notes
- **Kali / Debian / Ubuntu:** `sudo apt install -y python3-venv python3-dev build-essential libxcb-cursor0 libxcb-xinerama0 libgl1`.
  Do not upgrade pip inside the venv (pip 26.3 crashed on Python 3.14 with a `rich` import error).
- **Windows:** `insightface` may need *Microsoft C++ Build Tools*.
- **Sound:** the voice lines use Qt Multimedia (bundled with PySide6). If you hear nothing, check the
  system output device; the app still works silently and every instruction is also shown on screen.

## Model files

The recognition model (InsightFace `buffalo_l`: SCRFD detector + ArcFace R50) is **included** in
`models/buffalo_l/` (`det_10g.onnx`, `w600k_r50.onnx`). To restore it:
download https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip and copy only
those two files into `models/buffalo_l/`. The app never downloads anything by itself.

## Launch

```bash
python main.py
```

## Upgrading from the first release (your existing students)

Copy your **`database/campus_id.db` and `database/campus_id.key`** into this project's `database/` folder
(or unzip this release over the old folder; the zip does not contain a database so it cannot overwrite yours).
On first launch the database is migrated to schema v2 in a single transaction, after saving a byte-for-byte
backup as `database/campus_id.db.v1.bak`. Your students, names, IDs, photos and face data are preserved.
Students registered with the first release have **front samples only**; they are still recognised, but
re-registering them captures the left and right views too.

## Using it

**ADD NEW FACE** - the app guides the student through three stages: **front, left, right** (4 samples each).
Each sample is only taken when *all* of these hold for 3 consecutive frames: exactly one face; the whole face
inside the oval; right size; landmarks plausible; detector confidence >= 0.78; enough light and contrast; sharp;
no dark glasses detected; head level; head turned as requested (front within 12 degrees, left/right 20-50);
and the student is holding still. Whatever is wrong is shown as an instruction. After all 12 samples the form
appears (full name + School ID). Saving is refused for an empty/invalid name or ID, an existing School ID, or a
face that already belongs to a registered student.

**IDENTIFY FACE** - scanning never stops. A student is verified only after 5 consecutive frames agree; the photo,
name, School ID and **IDENTITY VERIFIED** show for exactly 3 seconds, then scanning resumes. While the same student
stays in front of the camera nothing is repeated; they are announced again after leaving (1.5 s) and returning. A
different student is identified straight away. A stranger gets **UNKNOWN FACE** once. If two people are in view,
nobody is identified.

**Name and School ID rules** (enforced while typing *and* when saving): the **name** accepts letters (any language,
e.g. ñ, é) and spaces only. The **School ID** accepts numbers only, exactly 9 digits, and the dashes appear by
themselves as you type: type `250448810` and you get `25-0448-810`. Backspace right after an automatic dash removes the
dash together with the digit before it. IDs are compared without dashes, so `250448810` and `25-0448-810` are the same ID
and cannot both be registered. An ID registered with the first release (e.g. `283274741`) is shown in the standard format
and is saved in that format the next time you press Save Changes; searching by digits (with or without dashes) finds it.

**MANAGE STUDENTS** - search by name or School ID, view the reference photo, edit the name and School ID, delete
(with a confirmation). Edits update the existing record in place; a duplicate School ID is refused; deletion removes
the student, photo, all face data and the search-index entries in one transaction.

## Voice lines

Only the recordings that really exist in `Voice Line/` are used (`config.VOICE_FILES`); events with no recording
are shown on screen instead. One player, never overlapping: a more important line replaces a less important one,
a less important one is dropped, and every event has a cooldown.

| Situation | File | Notes |
|---|---|---|
| Registration starts | `Please Remove Your Glasses.mp3`, then `Please Remove Your Hat.mp3` | played once, in sequence |
| Student must stop moving (registration) | `Please Hold Still.mp3` | cooldown 6 s |
| More than one person in frame | `Please Step Aside.mp3` | registration and identification, cooldown 8 s |
| Identity verified | `Welcome Back.mp3` | once per visit |
| Unknown face | `Please Try Again.mp3` | once per visit, cooldown 8 s |
| Registration restarted (a different person appeared) | `Please Try Again.mp3` | |
| Look straight / turn left / turn right / face not found / poor light / registration successful | *(no recording)* | on-screen text only |

`Voice Line/Welcome back.mp3` is a byte-identical duplicate of `Welcome Back.mp3` (same MD5). It is not used and can
be deleted; on Windows/macOS the two names collide because those file systems ignore case.

## Recognition design

- ArcFace embeddings (512-d), L2-normalised, cosine similarity. All thresholds are in `config.py`.
- Per student the index holds **one template per pose** (the normalised mean of that pose's samples): <= 3 vectors.
- A face matches only if best score >= 0.45 **and** it beats the runner-up *student* by >= 0.08. Scores in
  0.35-0.45, or ambiguous between two students, are *uncertain* and never identify anyone; below 0.35 is a clear unknown.
- **Look-alikes:** when a face resembles *two* registered students (runner-up score >= 0.30), the evidence needed to name
  either is raised to score >= 0.55 and a lead of >= 0.12 over the other student. Otherwise the result is *uncertain*
  and nobody is named. When a new student resembles an existing one, registration shows a note and this stricter rule
  applies to both. Identical twins and very close look-alikes may therefore be reported as "uncertain" rather than
  guessed. That is deliberate: a miss is better than naming the wrong student.
- Side templates + a head-turn tolerance of 45 degrees let identification work across the registered angles.
- Head pose is estimated from the 5 detector landmarks in the face's own axes (a tilted head is not mistaken for a
  turned one); the angle is an approximation, tunable via `POSE_NOSE_K`, `FRONT_YAW_MAX`, `SIDE_YAW_RANGE`.
- Thresholds were sanity-checked on 11 real identities (65 different-person pairs: mean 0.00, max 0.21; one
  same-person pair across different photos: 0.78). That is a small sample: **re-check the thresholds with your own
  camera, lighting and students** before relying on them. A false identification is treated as worse than a miss.

## Data structures, speed and memory

Search structure (`recognition/index.py`): one contiguous float32 matrix of templates + two hash maps
(`(student, pose) -> row`, `student -> rows`).

| Operation | Time | Notes |
|---|---|---|
| Find a face among N students | O(3N x 512) - one BLAS mat-vec + O(3N) top-k | measured below |
| Follow a face already identified (every frame after the first) | **O(3 x 512)** | compares with that student's own templates only |
| Follow an already-announced unknown face | O(512) | no search |
| Register a student | O(512) amortised | capacity doubles when full |
| Delete a student | O(512) per template | last row swapped into the hole |
| Memory | 6 KB per student | 10,000 students = 61 MB |

Measured on a single CPU core (NumPy, random unit vectors):

| Students | Exact search (used) | FAISS flat | FAISS HNSW | HNSW build |
|---|---|---|---|---|
| 1,000 | 0.3 ms | 0.3 ms | 0.25 ms | 0.5 s |
| 10,000 | 3.7 ms | 3.6 ms | 0.43 ms | 14 s |
| 50,000 | 22 ms | 25 ms | 0.55 ms | 126 s |
| 150,000 | 76 ms | 77 ms | n/a | n/a |

**Why not FAISS/HNSW:** one model inference per frame costs ~100-500 ms on CPU, so a 4-22 ms exact search is not
the bottleneck, and the tracking above means the full search runs only when a *new* face appears, not per frame.
HNSW would add a dependency, takes 14 s (10k) to 126 s (50k students) to build, cannot delete a single vector
(the Manage Students delete would force a rebuild), and is approximate - a missed neighbour would corrupt the
runner-up margin that guards against false identification. Beyond roughly 300,000 students an approximate index
becomes worthwhile; below that exact search is faster to maintain and safer.

Other measures: analysis capped at ~10/s with a face present and ~4/s otherwise; an unchanged empty scene is not
analysed at all (1 model run for ~120 camera frames in the test); the analyser always works on the newest frame
only (single-slot mailbox, no backlog); the preview is capped at 24 fps and wraps the camera buffer without
copying; one shared model instance; the student list loads text only (photos only on selection); one reused audio
player; threads and the webcam are released when leaving a screen and on exit.

**Index consistency.** SQLite is the source of truth. The index is an encrypted cache file (`database/face_index.bin`)
stamped with the database's *biometric generation* (bumped inside the same transaction as every add/delete). On start
the file is used only if its generation and student count match the database; otherwise (crash, missing, corrupt,
tampered, key change) it is rebuilt from SQLite. Edits to a name/ID do not touch biometrics, so they need no index
change. If an index update fails after a commit, the index is rebuilt immediately.

## Accuracy: what is and is not promised

No face-recognition system, including this one, is 100% accurate, and nothing here claims that. What the design does is
make a *wrong name* much less likely than *no name*: five agreeing frames, a minimum score, a minimum lead over the
runner-up, the stricter look-alike rule above, quality gates (size, centring, sharpness, light, pose, dark glasses), and
refusal when two people are in view. Ordinary hairstyle and makeup changes affect the model much less than the face
structure it measures, but a big change can lower the score; the result is then "hold still" or "unknown", never a
guess. If a student changes their look a lot, delete and re-register them so the stored face data matches how they look now.

## Data protection

Embeddings, reference photos and the index file are encrypted with Fernet (AES-128-CBC + HMAC). The key lives in
`database/campus_id.key` (owner-only permissions on Linux/macOS). This protects a copied `.db` file, but anyone who
can read the whole folder can read the key too; protect the folder itself (disk encryption, OS permissions).
Names and School IDs are stored as plain text. **Back up the `.db` and `.key` together.**

## Limits you should know about

- **Glasses, hats and masks cannot be reliably detected** with this model. The app instructs the student (voice +
  screen) and rejects what it can measure: dark/sunglasses (eye region much darker than the cheeks), masks (usually a
  lower detector confidence) and blur. Clear glasses, caps and hair over the forehead are *not* detected.
- It can never be 100% accurate. Uncertain results are rejected rather than guessed.
- The "inside the circle" check uses the face box, not the exact outline.
- Names accept letters and spaces only, so punctuation such as the period in "Jr." or "Ma." is not accepted.
- Only the face guide is an oval; every box, button, field and list is square.

## Tests

```bash
python -m pytest                      # about 9 minutes on one CPU core
```

Actually run and passing: database (create, CRUD, search, cascade delete, encryption at rest, key problems, v1 -> v2
migration and its rollback), index (random-operation invariants against a naive model, persistence, tampering,
concurrency, speed guard), service (database/index consistency incl. crash recovery), quality rules, identification and
registration logic with simulated frames, voice manager (no overlap, priorities, cooldowns, sequences, real MP3
decoding), the real model (embeddings, pose sign and tilt-invariance, quality rejection, dark glasses), and the full UI
with a fake webcam (registration, duplicates, validation, Manage Students edit/delete, continuous identification,
3-second display, no repeats, leave-and-return, different student, unknown face, multiple faces, deleted student,
restart persistence, missing camera, camera release, memory and thread behaviour).

**Not testable without real hardware/people** (so not claimed): a real person turning their head (the sample photos
cannot; in the UI tests the head-turn angle and detector confidence are scripted while detection and embeddings are
real), audible sound output, real glasses/hats, real lighting, and threshold tuning on your students.

## Project layout

```
main.py                    entry point
config.py                  paths, thresholds, timings, voice mapping
validation.py              name / School ID rules and the 25-0448-810 formatter
database/database.py       SQLite schema v2, transactions, migration, encryption
audio/voice.py             voice-line manager
recognition/engine.py      InsightFace + measurements (pose, sharpness, light)
recognition/quality.py     enrolment / identification rules
recognition/guide.py       oval guide geometry
recognition/index.py       in-memory search index + persistence
recognition/service.py     keeps SQLite and the index consistent
recognition/workflow.py    Identifier (tracking) and Enroller (3 angles)
recognition/camera.py      capture + analysis threads
ui/                        PySide6 screens, square theme (styles.py), name / School ID inputs (widgets.py)
assets/logo.png            Universidad de Dagupan seal (cut to a circle); app_icon.png is the window icon
tests/                     pytest suite
```

## Admin PIN and student transfer
Manage Students asks for the PIN in `config.ADMIN_PIN`. Tick students (or Select all), choose Export Selected, then use Import on another machine. Existing School IDs are skipped. Bundle files are not encrypted: delete them after importing.


RUN:
cd ~/CAMPUS-ID
source .venv/bin/activate
python main.py