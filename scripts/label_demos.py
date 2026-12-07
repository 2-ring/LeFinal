"""Play the stand and wrist views of each unlabeled demo and collect task instructions."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile

from molmo_capture import episode_folder, episode_indices

LABELS = (
    "put the red tape in the clear plastic bin",
    "put the red tape on the green plate",
    "put the purple cube on the green plate",
    "put the purple block in the clear plastic bin",
)

DATA = Path(__file__).resolve().parents[1] / "data"


def play_episode(dataset, info, index, player):
    compact = episode_folder(dataset, index)
    if compact.is_dir():
        source = ["-vf", "scale=-2:360", str(compact.resolve() / "views.mkv")]
    else:
        inputs = []
        for view in ("stand", "wrist"):
            path = info["video_path"].format(
                episode_chunk=index // info["chunks_size"], episode_index=index,
                video_key=f"observation.images.{view}",
            )
            if not (dataset / path).is_file():
                raise FileNotFoundError(dataset / path)
            inputs.append(f"movie={path}:dec_threads=2,scale=-2:360[{view}]")
        graph = ";".join([*inputs, "[stand][wrist]hstack=shortest=1"])
        source = ["-f", "lavfi", graph]
    result = subprocess.run(
        [player, "-hide_banner", "-loglevel", "error", "-autoexit", "-an",
         "-window_title", f"Demo {index}  |  Stand (left)  /  Wrist (right)", *source],
        cwd=dataset, stderr=subprocess.PIPE, text=True,
    )
    # ffplay can exit successfully even when it fails to open a video or window.
    if result.returncode or result.stderr.strip():
        raise RuntimeError(f"Could not play episode {index}: {result.stderr.strip() or result.returncode}")


def save_labels(path, labels):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(labels, temp, indent=2, ensure_ascii=False)
            temp.write("\n")
            temp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def first_frame(dataset, info, index):
    import cv2

    compact = episode_folder(dataset, index)
    if compact.is_dir():
        paths = [compact / "views.mkv"]
    else:
        paths = [dataset / info["video_path"].format(
            episode_chunk=index // info["chunks_size"], episode_index=index,
            video_key=f"observation.images.{view}") for view in ("stand", "wrist")]
    images = []
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        try:
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"Could not read first frame of {path}")
            images.append(cv2.resize(frame, (896 if compact.is_dir() else 448, 448)))
        finally:
            capture.release()
    return cv2.cvtColor(cv2.hconcat(images), cv2.COLOR_BGR2RGB)


def review_first_frames(dataset, info, episodes, label_path, labels):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image, ImageTk

    suggestions_path = label_path.with_name(label_path.stem + ".suggestions.json")
    suggestions = json.loads(suggestions_path.read_text()) if suggestions_path.exists() else {}
    pending = episodes
    window = tk.Tk()
    window.title("Label demos")
    status = tk.Label(window, font=("Arial", 16))
    status.pack(pady=8)
    image_label = tk.Label(window)
    image_label.pack()
    tk.Label(window, text="Stand (left) · Wrist (right) — Enter confirms · 1–4 changes the selection").pack(pady=8)
    position = next((n for n, i in enumerate(pending) if str(i) not in labels), 0)
    selected = tk.StringVar()
    suggestion_text = tk.Label(window)
    suggestion_text.pack(pady=4)

    def show():
        if position == len(pending):
            window.destroy()
            return
        index = pending[position]
        preview = ImageTk.PhotoImage(Image.fromarray(first_frame(dataset, info, index)))
        image_label.configure(image=preview)
        image_label.image = preview
        status.configure(text=f"Episode {index} · {position + 1} of {len(episodes)} · {len(labels)} confirmed")
        saved = labels.get(str(index))
        suggested = suggestions.get(str(index))
        selected.set(saved or suggested or "")
        suggestion_text.configure(text="Saved label" if saved else "Suggested label — please verify" if suggested else "Choose a label")


    def choose():
        nonlocal position
        index = pending[position]
        label = selected.get()
        if label not in LABELS:
            messagebox.showinfo("Choose a label", "Select one of the four labels before confirming.")
            return
        updated = {**labels, str(index): label}
        try:
            save_labels(label_path, updated)
        except OSError as error:
            messagebox.showerror("Could not save label", str(error))
            return
        labels.update(updated)
        print(f"Episode {index}: {label}", flush=True)
        position += 1
        show()

    def skip():
        nonlocal position
        position += 1
        show()

    def back():
        nonlocal position
        position = max(0, position - 1)
        show()

    for number, label in enumerate(LABELS, 1):
        tk.Radiobutton(window, text=f"{number}. {label}", anchor="w", variable=selected,
                       value=label).pack(fill="x", padx=12, pady=3)
        window.bind(str(number), lambda event, value=label: selected.set(value))
    tk.Button(window, text="Back (←)", command=back).pack(side="left", padx=12, pady=12)
    tk.Button(window, text="Confirm and next (Enter)", command=choose).pack(side="left", padx=12, pady=12)
    tk.Button(window, text="Skip (S)", command=skip).pack(side="left", padx=12, pady=12)
    tk.Button(window, text="Quit (Q)", command=window.destroy).pack(side="right", padx=12, pady=12)
    window.bind("<Return>", lambda event: choose())
    window.bind("<Left>", lambda event: back())
    window.bind("s", lambda event: skip())
    window.bind("q", lambda event: window.destroy())
    try:
        show()
        window.mainloop()
    finally:
        try:
            window.destroy()
        except tk.TclError:
            pass
    print(f"{sum(str(i) not in labels for i in episodes)} episodes still need labels.")


def review(dataset, label_path, player, first_frames=False):
    info_path = dataset / "meta/info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    episodes = episode_indices(dataset)
    if not episodes:
        raise ValueError(f"No recorded episodes in {dataset}")
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with label_path.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another demo labeling session is open.") from None
        labels = json.loads(label_path.read_text()) if label_path.exists() else {}
        if first_frames:
            review_first_frames(dataset, info, episodes, label_path, labels)
            return
        print(f"Labels: {label_path}\nAfter playback, type an instruction, /replay, /skip, or /quit.")
        for number, index in enumerate(episodes, start=1):
            key = str(index)
            if key in labels:
                continue
            print(f"\nDemo {number} of {len(episodes)} (episode {index})", flush=True)
            play_episode(dataset, info, index, player)
            while True:
                label = input("Task label: ").strip()
                if label == "/quit":
                    return
                if label == "/skip":
                    break
                if label == "/replay":
                    play_episode(dataset, info, index, player)
                elif label:
                    labels[key] = label
                    save_labels(label_path, labels)
                    print(f"Saved label for episode {index}.")
                    break
        remaining = sum(str(index) not in labels for index in episodes)
        print(f"Review finished. {remaining} episodes still need labels.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--first-frame", action="store_true", help="label first frames with four numbered choices")
    args = parser.parse_args()
    data = args.data_dir.expanduser().resolve()
    # Also work when launched via the environment's absolute Python path.
    bundled = Path(sys.executable).parent / "ffplay"
    player = str(bundled) if bundled.is_file() else shutil.which("ffplay")
    if not player and not args.first_frame:
        sys.exit("ffplay is required. Run this script with the so101 environment.")
    try:
        review(data / "diverse_demos", data / "demo_labels/diverse_demos.json", player, args.first_frame)
    except (EOFError, KeyboardInterrupt):
        print("\nReview stopped.")
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
