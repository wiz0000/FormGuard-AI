"""Modern, dependency-light Tkinter desktop interface."""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .config import (
    APP_NAME,
    APP_VERSION,
    DATASETS_DIR,
    POSE_MODEL_PATH,
    PROJECT_ROOT,
    SESSIONS_DIR,
    WORKOUT_CLASSES,
    WORKOUT_HINTS,
    ensure_runtime_directories,
    slugify,
)
from .ml import ModelRepository, TrainingResult, train_all_workouts
from .monitor import MonitoringSession, SessionSummary, VideoLabelerSession


COLORS = {
    "background": "#0b1020",
    "sidebar": "#11182a",
    "panel": "#151f34",
    "panel_alt": "#1c2942",
    "border": "#2a3a59",
    "text": "#f4f7fb",
    "muted": "#9eabc0",
    "primary": "#60a5fa",
    "primary_active": "#3b82f6",
    "success": "#4ade80",
    "warning": "#fbbf24",
    "danger": "#fb7185",
}


class WorkoutMonitorApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        ensure_runtime_directories()
        self.title(f"{APP_NAME} - Offline Workout Coach")
        self.geometry("1280x820")
        self.minsize(1080, 700)
        self.configure(bg=COLORS["background"])
        self.protocol("WM_DELETE_WINDOW", self._close)

        self._monitor_session: MonitoringSession | None = None
        self._labeler_session: VideoLabelerSession | None = None
        self._poll_job: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._train_messages: queue.Queue[tuple[str, object]] = queue.Queue()
        self._training_active = False

        self._configure_styles()
        self._build_shell()
        self.show_monitor()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=COLORS["background"])
        style.configure("Panel.TFrame", background=COLORS["panel"])
        style.configure("Sidebar.TFrame", background=COLORS["sidebar"])
        style.configure(
            "TLabel", background=COLORS["background"], foreground=COLORS["text"], font=("Segoe UI", 10)
        )
        style.configure("Muted.TLabel", foreground=COLORS["muted"], font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=COLORS["panel"], foreground=COLORS["text"])
        style.configure(
            "Title.TLabel", foreground=COLORS["text"], font=("Segoe UI Semibold", 26)
        )
        style.configure(
            "Heading.TLabel", foreground=COLORS["text"], font=("Segoe UI Semibold", 15)
        )
        style.configure(
            "Metric.TLabel", background=COLORS["panel"], foreground=COLORS["primary"], font=("Segoe UI Semibold", 25)
        )
        style.configure(
            "TButton",
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            borderwidth=0,
            padding=(14, 9),
            font=("Segoe UI Semibold", 10),
        )
        style.map("TButton", background=[("active", COLORS["border"]), ("disabled", COLORS["panel"])] )
        style.configure("Primary.TButton", background=COLORS["primary_active"], foreground="#ffffff")
        style.map("Primary.TButton", background=[("active", COLORS["primary"]), ("disabled", COLORS["border"])] )
        style.configure("Danger.TButton", background="#9f1239", foreground="#ffffff")
        style.map("Danger.TButton", background=[("active", "#be123c")])
        style.configure(
            "TCombobox",
            fieldbackground=COLORS["panel_alt"],
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            arrowcolor=COLORS["text"],
            padding=8,
        )
        style.map("TCombobox", fieldbackground=[("readonly", COLORS["panel_alt"])] )
        style.configure(
            "TEntry", fieldbackground=COLORS["panel_alt"], foreground=COLORS["text"], insertcolor=COLORS["text"], padding=8
        )
        style.configure(
            "Treeview",
            background=COLORS["panel"],
            fieldbackground=COLORS["panel"],
            foreground=COLORS["text"],
            rowheight=30,
            borderwidth=0,
        )
        style.configure(
            "Treeview.Heading", background=COLORS["panel_alt"], foreground=COLORS["text"], font=("Segoe UI Semibold", 10)
        )
        style.map("Treeview", background=[("selected", COLORS["primary_active"])] )
        style.configure("Horizontal.TProgressbar", troughcolor=COLORS["panel_alt"], background=COLORS["primary"])

    def _build_shell(self) -> None:
        shell = ttk.Frame(self)
        shell.pack(fill="both", expand=True)
        shell.columnconfigure(1, weight=1)
        shell.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(shell, style="Sidebar.TFrame", width=225)
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)
        self.content = ttk.Frame(shell, padding=(34, 28))
        self.content.grid(row=0, column=1, sticky="nsew")

        brand = tk.Frame(sidebar, bg=COLORS["sidebar"])
        brand.pack(fill="x", padx=22, pady=(28, 35))
        tk.Label(
            brand, text="FG", bg=COLORS["primary_active"], fg="white", font=("Segoe UI Semibold", 14), width=3, height=1
        ).pack(side="left")
        tk.Label(
            brand, text="FormGuard\nAI", bg=COLORS["sidebar"], fg=COLORS["text"], justify="left", font=("Segoe UI Semibold", 14)
        ).pack(side="left", padx=10)

        nav_items = (
            ("Live monitor", self.show_monitor),
            ("Label videos", self.show_labeler),
            ("Train models", self.show_training),
            ("About", self.show_about),
        )
        for label, command in nav_items:
            tk.Button(
                sidebar,
                text=label,
                command=command,
                anchor="w",
                bg=COLORS["sidebar"],
                activebackground=COLORS["panel_alt"],
                fg=COLORS["muted"],
                activeforeground=COLORS["text"],
                bd=0,
                padx=24,
                pady=13,
                font=("Segoe UI Semibold", 10),
                cursor="hand2",
            ).pack(fill="x", padx=10, pady=2)

        tk.Label(
            sidebar,
            text=f"Offline • v{APP_VERSION}",
            bg=COLORS["sidebar"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="bottom", pady=20)

    def _cancel_poll(self) -> None:
        if self._poll_job:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None

    def _clear_content(self) -> None:
        self._cancel_poll()
        if self._monitor_session:
            self._monitor_session.stop()
            self._monitor_session = None
        if self._labeler_session:
            self._labeler_session.stop()
            self._labeler_session = None
        self._photo = None
        for child in self.content.winfo_children():
            child.destroy()
        self.content.columnconfigure(0, weight=1)
        self.content.rowconfigure(0, weight=0)

    def _page_header(self, title: str, subtitle: str) -> None:
        ttk.Label(self.content, text=title, style="Title.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(self.content, text=subtitle, style="Muted.TLabel", wraplength=850).grid(
            row=1, column=0, sticky="w", pady=(5, 22)
        )

    @staticmethod
    def _format_time(seconds: float) -> str:
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _set_video_image(self, label: tk.Label, frame_bgr: object, size: tuple[int, int]) -> None:
        array = frame_bgr
        image = Image.fromarray(array[:, :, ::-1])
        image.thumbnail(size, Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", size, COLORS["panel"])
        x = (size[0] - image.width) // 2
        y = (size[1] - image.height) // 2
        canvas.paste(image, (x, y))
        self._photo = ImageTk.PhotoImage(canvas)
        label.configure(image=self._photo, text="")

    # Live monitoring -----------------------------------------------------
    def show_monitor(self) -> None:
        self._clear_content()
        self._page_header("Live workout monitor", "Choose a workout before the camera starts. All video processing remains on this computer.")

        body = ttk.Frame(self.content)
        body.grid(row=2, column=0, sticky="nsew")
        self.content.rowconfigure(2, weight=1)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        camera_panel = tk.Frame(body, bg=COLORS["panel"], highlightbackground=COLORS["border"], highlightthickness=1)
        camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.monitor_video = tk.Label(
            camera_panel,
            text="Camera is off\n\nSelect a trained workout and start when ready.",
            bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 13), justify="center"
        )
        self.monitor_video.pack(fill="both", expand=True, padx=10, pady=10)

        controls = ttk.Frame(body, style="Panel.TFrame", padding=20)
        controls.grid(row=0, column=1, sticky="nsew")
        ttk.Label(controls, text="Workout", style="Panel.TLabel", font=("Segoe UI Semibold", 10)).pack(anchor="w")
        self.monitor_workout = tk.StringVar(value=next(iter(WORKOUT_CLASSES)))
        workout_box = ttk.Combobox(
            controls, textvariable=self.monitor_workout, values=list(WORKOUT_CLASSES), state="readonly"
        )
        workout_box.pack(fill="x", pady=(7, 6))
        workout_box.bind("<<ComboboxSelected>>", lambda _event: self._refresh_monitor_details())
        self.monitor_hint = ttk.Label(controls, style="Panel.TLabel", wraplength=250, foreground=COLORS["muted"])
        self.monitor_hint.pack(anchor="w", pady=(3, 12))
        self.model_status = ttk.Label(controls, style="Panel.TLabel")
        self.model_status.pack(anchor="w", pady=(0, 18))

        ttk.Separator(controls, orient="horizontal").pack(fill="x", pady=(0, 14))
        self.posture_value = ttk.Label(controls, text="Waiting", style="Metric.TLabel", wraplength=250)
        self.posture_value.pack(anchor="w")
        self.confidence_value = ttk.Label(controls, text="Confidence 0%", style="Panel.TLabel")
        self.confidence_value.pack(anchor="w", pady=(3, 6))
        self.feedback_value = ttk.Label(
            controls, text="Select a workout to begin.", style="Panel.TLabel",
            foreground=COLORS["muted"], wraplength=250
        )
        self.feedback_value.pack(anchor="w", pady=(0, 15))

        metric_row = ttk.Frame(controls, style="Panel.TFrame")
        metric_row.pack(fill="x", pady=(0, 15))
        right = ttk.Frame(metric_row, style="Panel.TFrame")
        right.pack(side="left", fill="x", expand=True)
        ttk.Label(right, text="ELAPSED", style="Panel.TLabel", foreground=COLORS["muted"]).pack(anchor="w")
        self.time_value = ttk.Label(right, text="00:00", style="Metric.TLabel")
        self.time_value.pack(anchor="w")

        self.monitor_button = ttk.Button(controls, text="Start camera", style="Primary.TButton", command=self._start_monitor)
        self.monitor_button.pack(fill="x", side="bottom")
        self._refresh_monitor_details()

    def _refresh_monitor_details(self) -> None:
        workout = self.monitor_workout.get()
        self.monitor_hint.configure(text=WORKOUT_HINTS[workout])
        ready = ModelRepository().model_exists(workout)
        self.model_status.configure(
            text="● Model ready" if ready else "● Model needs training",
            foreground=COLORS["success"] if ready else COLORS["warning"],
        )

    def _start_monitor(self) -> None:
        workout = self.monitor_workout.get()
        if not POSE_MODEL_PATH.is_file():
            messagebox.showerror("Pose model missing", "Run `python bootstrap.py` to install the bundled pose model.")
            return
        if not ModelRepository().model_exists(workout):
            messagebox.showwarning("Model not trained", f"Label examples and train the {workout} model first.")
            return
        self._monitor_session = MonitoringSession(workout)
        self._monitor_session.start()
        self.monitor_button.configure(text="Stop and view summary", style="Danger.TButton", command=self._stop_monitor)
        self._poll_monitor()

    def _poll_monitor(self) -> None:
        session = self._monitor_session
        if not session:
            return
        try:
            while True:
                error = session.errors.get_nowait()
                messagebox.showerror("Monitoring stopped", error)
                self._finish_monitor(show_summary=False)
                return
        except queue.Empty:
            pass
        latest = None
        try:
            while True:
                latest = session.frames.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._set_video_image(self.monitor_video, latest.frame_bgr, (780, 570))
            posture_color = (
                COLORS["success"] if latest.posture == "Good"
                else COLORS["muted"] if latest.posture in {"Ready", "Analyzing", "No pose detected"}
                else COLORS["warning"]
            )
            self.posture_value.configure(
                text=latest.posture,
                foreground=posture_color,
            )
            self.confidence_value.configure(text=f"Confidence {latest.confidence:.0%}")
            self.feedback_value.configure(
                text=latest.message,
                foreground=posture_color,
            )
            self.time_value.configure(text=self._format_time(latest.elapsed_seconds))
        self._poll_job = self.after(30, self._poll_monitor)

    def _stop_monitor(self) -> None:
        if self._monitor_session:
            self._monitor_session.stop()
        self._finish_monitor(show_summary=True)

    def _finish_monitor(self, show_summary: bool) -> None:
        self._cancel_poll()
        session = self._monitor_session
        self._monitor_session = None
        if not session:
            return
        summary = None
        try:
            summary = session.finished.get(timeout=0.5)
        except queue.Empty:
            pass
        self.monitor_button.configure(text="Start camera", style="Primary.TButton", command=self._start_monitor)
        if summary:
            self._save_summary(summary)
            if show_summary:
                self._show_summary(summary)

    def _save_summary(self, summary: SessionSummary) -> None:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = SESSIONS_DIR / f"{stamp}_{slugify(summary.workout)}.json"
        path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

    def _show_summary(self, summary: SessionSummary) -> None:
        window = tk.Toplevel(self)
        window.title("Session summary")
        window.geometry("520x520")
        window.configure(bg=COLORS["background"])
        window.transient(self)
        window.grab_set()
        ttk.Label(window, text="Session complete", style="Title.TLabel").pack(anchor="w", padx=30, pady=(28, 4))
        ttk.Label(window, text=summary.workout, style="Muted.TLabel").pack(anchor="w", padx=30, pady=(0, 24))
        panel = ttk.Frame(window, style="Panel.TFrame", padding=22)
        panel.pack(fill="both", expand=True, padx=30, pady=(0, 20))
        rows = (
            ("Duration", self._format_time(summary.duration_seconds)),
            ("Average confidence", f"{summary.average_confidence:.0%}"),
        )
        for label, value in rows:
            row = ttk.Frame(panel, style="Panel.TFrame")
            row.pack(fill="x", pady=7)
            ttk.Label(row, text=label, style="Panel.TLabel", foreground=COLORS["muted"]).pack(side="left")
            ttk.Label(row, text=value, style="Panel.TLabel", font=("Segoe UI Semibold", 11)).pack(side="right")
        ttk.Label(panel, text="Posture distribution", style="Panel.TLabel", font=("Segoe UI Semibold", 11)).pack(anchor="w", pady=(20, 8))
        total = max(1, sum(summary.posture_counts.values()))
        for label, count in sorted(summary.posture_counts.items(), key=lambda item: item[1], reverse=True):
            ttk.Label(panel, text=f"{label}: {count / total:.0%}", style="Panel.TLabel").pack(anchor="w", pady=2)
        ttk.Button(window, text="Done", style="Primary.TButton", command=window.destroy).pack(fill="x", padx=30, pady=(0, 28))

    # Video labeling ------------------------------------------------------
    def show_labeler(self) -> None:
        self._clear_content()
        self._page_header("Label recorded repetitions", "Play a workout video, mark the start of a repetition, then save it with one posture label.")

        body = ttk.Frame(self.content)
        body.grid(row=2, column=0, sticky="nsew")
        self.content.rowconfigure(2, weight=1)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        video_panel = tk.Frame(body, bg=COLORS["panel"], highlightbackground=COLORS["border"], highlightthickness=1)
        video_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        self.label_video = tk.Label(
            video_panel, text="Open a recorded workout video", bg=COLORS["panel"], fg=COLORS["muted"], font=("Segoe UI", 13)
        )
        self.label_video.pack(fill="both", expand=True, padx=10, pady=10)
        playback = ttk.Frame(video_panel, style="Panel.TFrame", padding=(12, 0, 12, 12))
        playback.pack(fill="x")
        ttk.Button(playback, text="−5 seconds", command=lambda: self._label_seek(-5)).pack(side="left")
        self.pause_button = ttk.Button(playback, text="Pause", command=self._label_pause)
        self.pause_button.pack(side="left", padx=7)
        ttk.Button(playback, text="+5 seconds", command=lambda: self._label_seek(5)).pack(side="left")
        self.label_time = ttk.Label(playback, text="00:00 / 00:00", style="Panel.TLabel")
        self.label_time.pack(side="right")

        controls = ttk.Frame(body, style="Panel.TFrame", padding=20)
        controls.grid(row=0, column=1, sticky="nsew")
        self.label_workout = tk.StringVar(value=next(iter(WORKOUT_CLASSES)))
        self.label_class = tk.StringVar(value=WORKOUT_CLASSES[self.label_workout.get()][0])
        self.dataset_path = tk.StringVar(value=str(DATASETS_DIR / "workout_dataset.csv"))
        self.video_path = tk.StringVar()

        self._field(controls, "Workout")
        workout_box = ttk.Combobox(controls, textvariable=self.label_workout, values=list(WORKOUT_CLASSES), state="readonly")
        workout_box.pack(fill="x", pady=(5, 12))
        workout_box.bind("<<ComboboxSelected>>", lambda _event: self._update_label_classes())
        self._field(controls, "Posture label")
        self.label_box = ttk.Combobox(
            controls, textvariable=self.label_class, values=WORKOUT_CLASSES[self.label_workout.get()], state="readonly"
        )
        self.label_box.pack(fill="x", pady=(5, 12))

        self._field(controls, "Dataset CSV")
        ttk.Entry(controls, textvariable=self.dataset_path).pack(fill="x", pady=(5, 6))
        ttk.Button(controls, text="Choose dataset location", command=self._choose_dataset).pack(fill="x", pady=(0, 15))
        ttk.Button(controls, text="Open video", style="Primary.TButton", command=self._open_label_video).pack(fill="x")

        ttk.Separator(controls).pack(fill="x", pady=18)
        self.label_status = ttk.Label(
            controls, text="No repetition marked", style="Panel.TLabel", foreground=COLORS["muted"], wraplength=250
        )
        self.label_status.pack(anchor="w", pady=(0, 12))
        self.mark_button = ttk.Button(controls, text="Mark rep start", command=self._mark_rep, state="disabled")
        self.mark_button.pack(fill="x", pady=(0, 7))
        self.save_rep_button = ttk.Button(
            controls, text="End and save labeled rep", style="Primary.TButton", command=self._save_rep, state="disabled"
        )
        self.save_rep_button.pack(fill="x")
        ttk.Button(controls, text="Cancel current rep", command=self._cancel_rep).pack(fill="x", pady=(7, 0))

    def _field(self, parent: tk.Misc, text: str) -> None:
        ttk.Label(parent, text=text, style="Panel.TLabel", font=("Segoe UI Semibold", 10)).pack(anchor="w")

    def _update_label_classes(self) -> None:
        values = WORKOUT_CLASSES[self.label_workout.get()]
        self.label_box.configure(values=values)
        self.label_class.set(values[0])

    def _choose_dataset(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Choose dataset CSV", initialdir=DATASETS_DIR, initialfile="workout_dataset.csv", defaultextension=".csv", filetypes=[("CSV files", "*.csv")]
        )
        if path:
            self.dataset_path.set(path)

    def _open_label_video(self) -> None:
        if not POSE_MODEL_PATH.is_file():
            messagebox.showerror("Pose model missing", "Run `python bootstrap.py` before labeling videos.")
            return
        path = filedialog.askopenfilename(
            title="Open workout video", filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("All files", "*.*")]
        )
        if not path:
            return
        self._cancel_poll()
        if self._labeler_session:
            self._labeler_session.stop()
        self.video_path.set(path)
        self._labeler_session = VideoLabelerSession(path, self.label_workout.get(), self.dataset_path.get())
        self._labeler_session.start()
        self.mark_button.configure(state="normal")
        self.save_rep_button.configure(state="disabled")
        self.label_status.configure(text=f"Playing {Path(path).name}", foreground=COLORS["muted"])
        self._poll_labeler()

    def _poll_labeler(self) -> None:
        session = self._labeler_session
        if not session:
            return
        try:
            error = session.errors.get_nowait()
            messagebox.showerror("Video labeling stopped", error)
            return
        except queue.Empty:
            pass
        latest = None
        try:
            while True:
                latest = session.frames.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            if latest.ended:
                self.label_status.configure(text="Video complete", foreground=COLORS["success"])
                self.mark_button.configure(state="disabled")
            elif latest.frame_bgr is not None:
                self._set_video_image(self.label_video, latest.frame_bgr, (760, 500))
                self.label_time.configure(
                    text=f"{self._format_time(latest.timestamp_ms / 1000)} / {self._format_time(latest.duration_ms / 1000)}"
                )
                if latest.recording:
                    self.label_status.configure(
                        text=f"Recording repetition • {latest.recorded_pose_frames} pose frames captured",
                        foreground=COLORS["danger"],
                    )
        self._poll_job = self.after(30, self._poll_labeler)

    def _mark_rep(self) -> None:
        if not self._labeler_session:
            return
        try:
            self._labeler_session.begin_repetition()
            self.mark_button.configure(state="disabled")
            self.save_rep_button.configure(state="normal")
            self.label_status.configure(text="Recording repetition…", foreground=COLORS["danger"])
        except Exception as exc:
            messagebox.showerror("Cannot mark repetition", str(exc))

    def _save_rep(self) -> None:
        if not self._labeler_session:
            return
        try:
            rep_id, frames = self._labeler_session.save_repetition(self.label_class.get())
            self.mark_button.configure(state="normal")
            self.save_rep_button.configure(state="disabled")
            self.label_status.configure(
                text=f"Saved {frames} frames as {self.label_class.get()} • rep {rep_id[:8]}", foreground=COLORS["success"]
            )
        except Exception as exc:
            messagebox.showerror("Repetition not saved", str(exc))

    def _cancel_rep(self) -> None:
        if self._labeler_session:
            self._labeler_session.cancel_repetition()
            self.mark_button.configure(state="normal")
            self.save_rep_button.configure(state="disabled")
            self.label_status.configure(text="Current repetition discarded", foreground=COLORS["muted"])

    def _label_pause(self) -> None:
        if self._labeler_session:
            paused = self._labeler_session.toggle_pause()
            self.pause_button.configure(text="Resume" if paused else "Pause")

    def _label_seek(self, seconds: float) -> None:
        if self._labeler_session:
            if self._labeler_session.is_recording:
                messagebox.showwarning("Finish the repetition", "Save or cancel the current repetition before seeking.")
                return
            self._labeler_session.seek(seconds)

    # Training ------------------------------------------------------------
    def show_training(self) -> None:
        self._clear_content()
        self._page_header("Train posture models", "Models are trained separately for each workout. Frames from one repetition always stay in the same data split.")
        panel = ttk.Frame(self.content, style="Panel.TFrame", padding=24)
        panel.grid(row=2, column=0, sticky="nsew")
        self.content.rowconfigure(2, weight=1)

        top = ttk.Frame(panel, style="Panel.TFrame")
        top.pack(fill="x")
        self.train_dataset = tk.StringVar(value=str(DATASETS_DIR / "workout_dataset.csv"))
        ttk.Entry(top, textvariable=self.train_dataset).pack(side="left", fill="x", expand=True)
        ttk.Button(top, text="Browse", command=self._browse_train_dataset).pack(side="left", padx=8)
        self.train_button = ttk.Button(top, text="Train available workouts", style="Primary.TButton", command=self._start_training)
        self.train_button.pack(side="left")

        self.train_progress = ttk.Progressbar(panel, mode="determinate")
        self.train_progress.pack(fill="x", pady=(18, 5))
        self.train_status = ttk.Label(panel, text="Select the CSV created by the video labeler.", style="Panel.TLabel", foreground=COLORS["muted"])
        self.train_status.pack(anchor="w", pady=(0, 18))

        columns = (
            "workout", "classes", "train", "val_accuracy", "test_accuracy", "precision", "recall", "f1"
        )
        self.results_tree = ttk.Treeview(panel, columns=columns, show="headings")
        headings = {
            "workout": "Workout", "classes": "Classes", "train": "Train samples",
            "val_accuracy": "Validation", "test_accuracy": "Test", "precision": "Precision",
            "recall": "Recall", "f1": "F1"
        }
        widths = {
            "workout": 190, "classes": 65, "train": 90, "val_accuracy": 90,
            "test_accuracy": 80, "precision": 80, "recall": 80, "f1": 75
        }
        for column in columns:
            self.results_tree.heading(column, text=headings[column])
            self.results_tree.column(column, width=widths[column], anchor="center" if column != "workout" else "w")
        self.results_tree.pack(fill="both", expand=True)
        ttk.Label(
            panel,
            text="Each class needs at least three complete labeled repetitions. Metrics and the test confusion matrix are saved with each model.",
            style="Panel.TLabel", foreground=COLORS["muted"], wraplength=900
        ).pack(anchor="w", pady=(15, 0))
        if self._training_active:
            self.train_button.configure(state="disabled")
            self.train_status.configure(text="Training continues in the background…")
            self._poll_training()

    def _browse_train_dataset(self) -> None:
        path = filedialog.askopenfilename(title="Open workout dataset", initialdir=DATASETS_DIR, filetypes=[("CSV files", "*.csv")])
        if path:
            self.train_dataset.set(path)

    def _start_training(self) -> None:
        if self._training_active:
            messagebox.showinfo("Training in progress", "The current model training run is still in progress.")
            return
        path = Path(self.train_dataset.get())
        if not path.is_file():
            messagebox.showerror("Dataset not found", str(path))
            return
        self.train_button.configure(state="disabled")
        self._training_active = True
        self.train_progress.configure(value=0, maximum=max(1, len(WORKOUT_CLASSES)))
        self.train_status.configure(text="Validating dataset…", foreground=COLORS["muted"])
        for row in self.results_tree.get_children():
            self.results_tree.delete(row)

        def progress(workout: str, index: int, total: int) -> None:
            self._train_messages.put(("progress", (workout, index, total)))

        def worker() -> None:
            try:
                results = train_all_workouts(path, progress)
                self._train_messages.put(("done", results))
            except Exception as exc:
                self._train_messages.put(("error", str(exc)))

        threading.Thread(target=worker, name="model-training", daemon=True).start()
        self._poll_training()

    def _poll_training(self) -> None:
        try:
            while True:
                kind, payload = self._train_messages.get_nowait()
                if kind == "progress":
                    workout, index, total = payload
                    self.train_progress.configure(maximum=total, value=index - 1)
                    self.train_status.configure(text=f"Training {workout} ({index} of {total})…")
                elif kind == "done":
                    results: list[TrainingResult] = payload
                    self._training_active = False
                    self.train_progress.configure(maximum=len(results), value=len(results))
                    self.train_status.configure(text=f"Training complete • {len(results)} model(s) saved", foreground=COLORS["success"])
                    for result in results:
                        self.results_tree.insert(
                            "", "end", values=(
                                result.workout,
                                len(result.classes),
                                result.training_samples,
                                f"{result.validation.accuracy:.1%}",
                                f"{result.testing.accuracy:.1%}",
                                f"{result.testing.precision_macro:.1%}",
                                f"{result.testing.recall_macro:.1%}",
                                f"{result.testing.f1_macro:.1%}",
                            )
                        )
                    self.train_button.configure(state="normal")
                    return
                elif kind == "error":
                    self._training_active = False
                    self.train_status.configure(text="Training failed", foreground=COLORS["danger"])
                    self.train_button.configure(state="normal")
                    messagebox.showerror("Training failed", str(payload))
                    return
        except queue.Empty:
            pass
        self._poll_job = self.after(100, self._poll_training)

    # About ---------------------------------------------------------------
    def show_about(self) -> None:
        self._clear_content()
        self._page_header("About FormGuard AI", "A fully offline desktop workflow for building and running posture classifiers from your own recordings.")
        panel = ttk.Frame(self.content, style="Panel.TFrame", padding=28)
        panel.grid(row=2, column=0, sticky="new")
        sections = (
            ("1. Label", "Open a recorded workout video. Mark each repetition and assign its posture class. Pose landmarks and biomechanical features are appended to CSV automatically."),
            ("2. Train", "Train one Random Forest classifier per workout. The application keeps repetitions intact across training, validation, and testing splits and saves all metrics."),
            ("3. Monitor", "Select a trained workout, then open the webcam. Predictions are smoothed across time, repetitions are counted with hysteresis, and a summary is saved after every session."),
        )
        for title, body in sections:
            ttk.Label(panel, text=title, style="Panel.TLabel", font=("Segoe UI Semibold", 14), foreground=COLORS["primary"]).pack(anchor="w", pady=(0, 5))
            ttk.Label(panel, text=body, style="Panel.TLabel", foreground=COLORS["muted"], wraplength=900).pack(anchor="w", pady=(0, 20))
        ttk.Label(panel, text="Privacy", style="Panel.TLabel", font=("Segoe UI Semibold", 14), foreground=COLORS["success"]).pack(anchor="w", pady=(5, 5))
        ttk.Label(
            panel,
            text="No video frame, landmark, dataset, or prediction is uploaded. MediaPipe inference, model training, and monitoring run locally.",
            style="Panel.TLabel", foreground=COLORS["muted"], wraplength=900
        ).pack(anchor="w")
        ttk.Label(panel, text=f"Project folder: {PROJECT_ROOT}", style="Panel.TLabel", foreground=COLORS["muted"]).pack(anchor="w", pady=(22, 0))

    def _close(self) -> None:
        self._cancel_poll()
        if self._monitor_session:
            self._monitor_session.stop()
        if self._labeler_session:
            self._labeler_session.stop()
        self.destroy()


def launch() -> None:
    WorkoutMonitorApp().mainloop()
