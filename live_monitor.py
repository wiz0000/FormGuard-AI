from __future__ import annotations

import os
import queue
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

from workout_monitor.config import (
    APP_NAME,
    POSE_MODEL_PATH,
    PROJECT_ROOT,
    WORKOUT_CLASSES,
    WORKOUT_HINTS,
    ensure_runtime_directories,
    model_paths,
)
from workout_monitor.corrections import DEFAULT_USER_HEIGHT_CM, spoken
from workout_monitor.ml import ModelRepository
from workout_monitor.monitor import MonitoringSession


VIDEO_BACKGROUND = "#080d18"

COLORS = {
    "background": "#0b1020",
    "panel": "#111a2c",
    "panel_alt": "#17233a",
    "border": "#2a3a59",
    "text": "#f4f7fb",
    "muted": "#9eabc0",
    "primary": "#60a5fa",
    "primary_active": "#3b82f6",
    "success": "#4ade80",
    "warning": "#fbbf24",
    "danger": "#fb7185",
}


class LiveMonitorApp(tk.Tk):

    def __init__(self) -> None:
        super().__init__()

        ensure_runtime_directories()

        self.title(f"{APP_NAME} - Live Monitor")
        self.geometry("1450x900")
        self.minsize(1150, 760)
        self.configure(bg=COLORS["background"])
        self.protocol("WM_DELETE_WINDOW", self._close)

        self._session: MonitoringSession | None = None
        self._poll_job: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self._icon_images: dict[str, ImageTk.PhotoImage] = {}
        self._icon_dir = PROJECT_ROOT / "workout_icons"
        self.voice_enabled = tk.BooleanVar(value=True)
        self.user_height = tk.StringVar(value=str(int(DEFAULT_USER_HEIGHT_CM)))
        self._last_spoken_repetitions = 0
        self._voice_lock = threading.Lock()

        self.workout = tk.StringVar(value="")

        self._configure_styles()
        self._build_ui()

    def _configure_styles(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure("TFrame", background=COLORS["background"])
        style.configure(
            "Panel.TFrame",
            background=COLORS["panel"],
        )
        style.configure(
            "TLabel",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=("Segoe UI", 10),
        )
        style.configure(
            "Title.TLabel",
            background=COLORS["background"],
            foreground=COLORS["text"],
            font=("Segoe UI Semibold", 28),
        )
        style.configure(
            "Subtitle.TLabel",
            background=COLORS["background"],
            foreground=COLORS["muted"],
            font=("Segoe UI", 10),
        )
        style.configure(
            "Panel.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["text"],
        )
        style.configure(
            "Metric.TLabel",
            background=COLORS["panel"],
            foreground=COLORS["primary"],
            font=("Segoe UI Semibold", 28),
        )
        style.configure(
            "TButton",
            background=COLORS["panel_alt"],
            foreground=COLORS["text"],
            borderwidth=0,
            padding=(15, 10),
            font=("Segoe UI Semibold", 10),
        )
        style.map(
            "TButton",
            background=[
                ("active", COLORS["border"]),
                ("disabled", COLORS["panel"]),
            ],
        )
        style.configure(
            "Primary.TButton",
            background=COLORS["primary_active"],
            foreground="#ffffff",
        )
        style.map(
            "Primary.TButton",
            background=[
                ("active", COLORS["primary"]),
                ("disabled", COLORS["border"]),
            ],
        )
        style.configure(
            "Danger.TButton",
            background="#9f1239",
            foreground="#ffffff",
        )
        style.map(
            "Danger.TButton",
            background=[("active", "#be123c")],
        )

    def _build_ui(self) -> None:
        root = ttk.Frame(self)
        root.pack(fill="both", expand=True, padx=24, pady=22)

        root.columnconfigure(0, weight=1)
        root.rowconfigure(3, weight=1)

        self._page_title = ttk.Label(
            root,
            text="AI Workout Monitor",
            style="Title.TLabel",
        )
        self._page_title.grid(row=0, column=0, sticky="w")

        self._page_subtitle = ttk.Label(
            root,
            text="Private, local posture feedback powered by your trained workout models",
            style="Subtitle.TLabel",
        )
        self._page_subtitle.grid(row=1, column=0, sticky="w", pady=(4, 18))

        selector = tk.Frame(root, bg=COLORS["background"])
        self._workout_selector = selector
        selector.grid(row=2, column=0, sticky="ew", pady=(0, 18))

        for column in range(3):
            selector.columnconfigure(column, weight=1)

        self._workout_cards: dict[str, tk.Frame] = {}

        for index, name in enumerate(WORKOUT_CLASSES):
            row = index // 3
            column = index % 3

            card = tk.Frame(
                selector,
                bg=COLORS["panel"],
                highlightbackground=COLORS["border"],
                highlightcolor="#60d8b0",
                highlightthickness=1,
                cursor="hand2",
            )
            card.grid(
                row=row,
                column=column,
                sticky="ew",
                padx=(0 if column == 0 else 5, 5 if column < 2 else 0),
                pady=(0 if row == 0 else 8, 0),
                ipady=7,
            )
            self._workout_cards[name] = card

            icon_tile = tk.Frame(
                card,
                bg=COLORS["panel_alt"],
                width=72,
                height=72,
            )
            icon_tile.pack(anchor="w", padx=14, pady=(9, 4))
            icon_tile.pack_propagate(False)

            icon = self._load_workout_icon(name, icon_tile)
            icon.pack(fill="both", expand=True)

            title = tk.Label(
                card,
                text=name,
                bg=COLORS["panel"],
                fg=COLORS["text"],
                font=("Segoe UI Semibold", 11),
                anchor="w",
            )
            title.pack(fill="x", padx=14)

            classes = tk.Label(
                card,
                text=f"{len(WORKOUT_CLASSES[name])} posture classes",
                bg=COLORS["panel"],
                fg=COLORS["muted"],
                font=("Segoe UI", 8),
                anchor="w",
            )
            classes.pack(fill="x", padx=14, pady=(2, 11))

            for widget in (card, icon_tile, icon, title, classes):
                widget.bind(
                    "<Button-1>",
                    lambda _event, workout=name: self._select_workout(workout),
                )

        main = tk.Frame(
            root,
            bg=COLORS["background"],
        )
        main.grid(row=3, column=0, sticky="nsew")
        main.columnconfigure(0, weight=7)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        camera_panel = tk.Frame(
            main,
            bg="#080d18",
            highlightbackground="#243452",
            highlightthickness=1,
        )
        camera_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        camera_panel.rowconfigure(0, weight=1)
        camera_panel.columnconfigure(0, weight=1)

        self.video = tk.Label(
            camera_panel,
            text="CHOOSE A WORKOUT\n\nSelect a workout above to start the live camera.",
            bg=VIDEO_BACKGROUND,
            fg="#8191ad",
            font=("Segoe UI Semibold", 15),
            justify="center",
        )
        self.video.grid(row=0, column=0, sticky="nsew")

        live_badge = tk.Label(
            camera_panel,
            text="  ●  LIVE CAMERA  ",
            bg="#10231f",
            fg="#70e1bd",
            font=("Segoe UI Semibold", 9),
            padx=7,
            pady=4,
        )
        live_badge.place(in_=self.video, relx=0.015, rely=0.02, anchor="nw")

        self.back_button = tk.Button(
            camera_panel,
            text="←  Choose Another Workout",
            command=self._back_to_workouts,
            bg=COLORS["panel_alt"],
            fg=COLORS["text"],
            activebackground=COLORS["border"],
            activeforeground="#ffffff",
            relief="flat",
            bd=0,
            padx=14,
            pady=7,
            font=("Segoe UI Semibold", 9),
            cursor="hand2",
        )

        status = tk.Frame(
            main,
            bg=COLORS["panel"],
            highlightbackground="#243452",
            highlightthickness=1,
            padx=22,
            pady=22,
        )
        status.grid(row=0, column=1, sticky="nsew")
        status.grid_rowconfigure(8, weight=1)

        tk.Label(
            status,
            text="LIVE MONITOR",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 9),
        ).pack(anchor="w")

        self.selected_workout = tk.Label(
            status,
            text="Choose a workout",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI Semibold", 18),
            wraplength=260,
            justify="left",
        )
        self.selected_workout.pack(anchor="w", pady=(5, 12))

        self.hint = tk.Label(
            status,
            text="",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
            wraplength=260,
            justify="left",
        )
        self.hint.pack(anchor="w", pady=(0, 14))

        self.model_status = tk.Label(
            status,
            text="Select a workout card to begin.",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 9),
            wraplength=260,
            justify="left",
        )
        self.model_status.pack(anchor="w", pady=(0, 10))

        calibration = tk.Frame(status, bg=COLORS["panel_alt"], padx=10, pady=9)
        calibration.pack(fill="x", pady=(0, 14))

        self.calibration_title = tk.Label(
            calibration,
            text="CAMERA SETUP  •  WAITING",
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 8),
        )
        self.calibration_title.pack(anchor="w")

        self.calibration_score = tk.Label(
            calibration,
            text="--",
            bg=COLORS["panel_alt"],
            fg=COLORS["primary"],
            font=("Segoe UI Semibold", 18),
        )
        self.calibration_score.pack(anchor="w", pady=(1, 0))

        self.calibration_message = tk.Label(
            calibration,
            text="Position yourself so your full body is visible.",
            bg=COLORS["panel_alt"],
            fg=COLORS["muted"],
            font=("Segoe UI", 8),
            wraplength=235,
            justify="left",
        )
        self.calibration_message.pack(anchor="w", pady=(1, 0))

        tk.Frame(
            status,
            bg=COLORS["border"],
            height=1,
        ).pack(fill="x", pady=(0, 18))

        tk.Label(
            status,
            text="POSTURE",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 8),
        ).pack(anchor="w")

        self.posture = tk.Label(
            status,
            text="Waiting",
            bg=COLORS["panel"],
            fg=COLORS["primary"],
            font=("Segoe UI Semibold", 25),
            wraplength=260,
            justify="left",
        )
        self.posture.pack(anchor="w", pady=(3, 0))

        voice_row = tk.Frame(status, bg=COLORS["panel"])
        voice_row.pack(fill="x", pady=(4, 8))

        self.voice_toggle = tk.Checkbutton(
            voice_row,
            text="Voice feedback",
            variable=self.voice_enabled,
            onvalue=True,
            offvalue=False,
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            activebackground=COLORS["panel"],
            activeforeground=COLORS["text"],
            selectcolor=COLORS["panel_alt"],
            font=("Segoe UI", 9),
            bd=0,
            highlightthickness=0,
            cursor="hand2",
        )
        self.voice_toggle.pack(anchor="w")

        height_row = tk.Frame(status, bg=COLORS["panel"])
        height_row.pack(fill="x", pady=(0, 6))
        tk.Label(
            height_row,
            text="Your height (cm)",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        ).pack(side="left")
        self.height_input = tk.Spinbox(
            height_row,
            from_=100,
            to=220,
            increment=1,
            width=5,
            textvariable=self.user_height,
            font=("Segoe UI", 9),
            justify="center",
        )
        self.height_input.pack(side="left", padx=(6, 0))

        self.confidence = tk.Label(
            status,
            text="Confidence 0%",
            bg=COLORS["panel"],
            fg=COLORS["text"],
            font=("Segoe UI", 10),
        )
        self.confidence.pack(anchor="w", pady=(3, 14))

        self.feedback = tk.Label(
            status,
            text="Choose a workout and start the camera.",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI", 10),
            wraplength=260,
            justify="left",
        )
        self.feedback.pack(anchor="w", pady=(0, 20))

        metrics = tk.Frame(status, bg=COLORS["panel"])
        metrics.pack(fill="x", pady=(0, 18))

        time_box = tk.Frame(metrics, bg=COLORS["panel"])
        time_box.pack(side="left", fill="x", expand=True)

        tk.Label(
            time_box,
            text="ELAPSED",
            bg=COLORS["panel"],
            fg=COLORS["muted"],
            font=("Segoe UI Semibold", 8),
        ).pack(anchor="w")

        self.elapsed = tk.Label(
            time_box,
            text="00:00",
            bg=COLORS["panel"],
            fg=COLORS["primary"],
            font=("Segoe UI Semibold", 24),
        )
        self.elapsed.pack(anchor="w")

        controls = tk.Frame(status, bg=COLORS["panel"])
        controls.pack(fill="x", side="bottom", pady=(4, 0), before=status.pack_slaves()[0])

        controls.columnconfigure(0, weight=1)

        self.stop_button = tk.Button(
            controls,
            text="Stop Workout",
            command=self._stop_workout,
            state="disabled",
            bg="#b31346",
            fg="#ffffff",
            activebackground="#d21a52",
            activeforeground="#ffffff",
            disabledforeground="#667085",
            relief="flat",
            bd=0,
            padx=8,
            pady=9,
            font=("Segoe UI Semibold", 9),
            cursor="hand2",
        )
        self.stop_button.grid(row=0, column=0, sticky="ew")

        self.footer_hint = tk.Label(
            root,
            text="Keep your whole body visible and face the camera at a slight angle.",
            bg=COLORS["background"],
            fg=COLORS["muted"],
            font=("Segoe UI", 9),
        )
        self.footer_hint.grid(row=4, column=0, sticky="w", pady=(12, 0))

    def _load_workout_icon(self, workout: str, parent: tk.Misc) -> tk.Label:
        filename = workout.lower().replace(" ", "_") + ".png"
        path = self._icon_dir / filename

        try:
            image = Image.open(path).convert("RGBA")
            image.thumbnail((70, 70), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            self._icon_images[workout] = photo
            return tk.Label(
                parent,
                image=photo,
                bg=COLORS["panel_alt"],
                bd=0,
                highlightthickness=0,
            )
        except (OSError, ValueError):
            pass

        fallback = tk.Label(
            parent,
            text="FG",
            bg=COLORS["panel_alt"],
            fg=COLORS["primary"],
            font=("Segoe UI Semibold", 16),
        )
        return fallback

    def _draw_workout_icon(self, canvas: tk.Canvas, workout: str) -> None:
        stroke = "#70e1bd"
        secondary = "#60a5fa"
        muted = "#7183a3"

        canvas.delete("all")

        def line(points, width=3, fill=stroke):
            canvas.create_line(
                *points, fill=fill, width=width,
                capstyle=tk.ROUND, joinstyle=tk.ROUND,
            )

        def circle(x, y, r, fill=stroke):
            canvas.create_oval(x-r, y-r, x+r, y+r, fill=fill, outline="")

        if workout == "Squat":
            circle(31, 10, 5)
            line((31, 16, 30, 25), 4)
            line((30, 21, 18, 19), 3)
            line((30, 21, 42, 19), 3)
            line((30, 25, 22, 34), 4)
            line((22, 34, 14, 31), 4)
            line((30, 25, 39, 34), 4)
            line((39, 34, 47, 31), 4)
            line((10, 48, 50, 48), 2, muted)

        elif workout == "Wall Sit":
            line((11, 7, 11, 50), 4, muted)
            circle(26, 14, 5)
            line((26, 20, 26, 30), 4)
            line((26, 24, 18, 27), 3)
            line((26, 30, 38, 30), 4)
            line((38, 30, 45, 40), 4)
            line((38, 30, 31, 40), 4)
            line((31, 40, 22, 40), 4)
            line((22, 40, 16, 47), 3)

        elif workout == "Standing March":
            circle(29, 10, 5)
            line((29, 16, 29, 31), 4)
            line((29, 21, 18, 15), 3)
            line((29, 21, 39, 28), 3)
            line((29, 31, 21, 40), 4)
            line((21, 40, 14, 33), 4)
            line((29, 31, 40, 31), 4)
            line((40, 31, 47, 24), 4)

        elif workout == "Standing Side Crunches":
            circle(31, 10, 5)
            line((30, 16, 26, 29), 4)
            line((28, 20, 18, 17), 3)
            line((27, 20, 38, 25), 3)
            line((26, 29, 18, 42), 4)
            line((26, 29, 38, 40), 4)
            line((18, 42, 12, 48), 3)
            line((38, 40, 44, 47), 3)
            line((38, 25, 42, 34), 3, secondary)
            line((42, 34, 38, 40), 3, secondary)

        elif workout == "Standing Leg Raises":
            circle(28, 10, 5)
            line((28, 16, 28, 31), 4)
            line((28, 21, 18, 27), 3)
            line((28, 21, 38, 27), 3)
            line((28, 31, 20, 44), 4)
            line((20, 44, 14, 48), 3)
            line((28, 31, 40, 34), 4)
            line((40, 34, 49, 25), 4)

        elif workout == "Static Lunges":
            circle(28, 10, 5)
            line((28, 16, 28, 28), 4)
            line((28, 21, 18, 27), 3)
            line((28, 21, 39, 24), 3)
            line((28, 28, 18, 36), 4)
            line((18, 36, 10, 47), 4)
            line((28, 28, 39, 37), 4)
            line((39, 37, 49, 47), 4)
            line((8, 49, 51, 49), 2, muted)

        else:
            circle(29, 11, 5)
            line((29, 17, 29, 31), 4)
            line((29, 21, 18, 27), 3)
            line((29, 21, 40, 27), 3)

    def _select_workout(self, workout: str) -> None:
        if self._session is not None:
            self._session.stop()
            self._finish(reset_selection=False)

        self.workout.set(workout)
        self.selected_workout.configure(text=workout)
        self.hint.configure(text=WORKOUT_HINTS[workout])

        self._collapse_workout_selector()

        ready = ModelRepository().model_exists(workout)
        if not ready:
            self.model_status.configure(
                text="● Model needs training",
                fg=COLORS["warning"],
            )
            self.video.configure(
                image="",
                text=f"MODEL NOT READY\n\nTrain the {workout} model first.",
                fg=COLORS["warning"],
            )
            self._set_card_state(workout)
            return

        self.model_status.configure(
            text="● Model ready • Starting camera...",
            fg=COLORS["success"],
        )
        self._set_card_state(workout)
        self._start_camera(workout)

    def _collapse_workout_selector(self) -> None:
        selector = getattr(self, "_workout_selector", None)
        if selector is not None:
            selector.grid_remove()

        if hasattr(self, "footer_hint"):
            self.footer_hint.grid_remove()

        self._show_camera_header(True)

        try:
            self.grid_rowconfigure(2, weight=0, minsize=0)
            self.grid_rowconfigure(3, weight=1)
            self.grid_rowconfigure(4, weight=0, minsize=0)
        except tk.TclError:
            pass

    def _back_to_workouts(self) -> None:
        if self._session is not None and not messagebox.askyesno(
            "Choose another workout",
            "Stop the current workout and go back to the workout list?",
        ):
            return

        self._finish(reset_selection=True)

        self._set_card_state("")
        self._workout_selector.grid()
        self.footer_hint.grid()
        self._show_camera_header(False)

    def _show_camera_header(self, camera: bool) -> None:
        if camera:
            self._page_title.grid_remove()
            self._page_subtitle.grid_remove()
            self.back_button.place(in_=self.video, relx=0.985, rely=0.02, anchor="ne")
            self.back_button.lift()
        else:
            self.back_button.place_forget()
            self._page_title.grid()
            self._page_subtitle.grid()

    def _set_card_state(self, selected: str) -> None:
        for name, card in self._workout_cards.items():
            if name == selected:
                card.configure(
                    bg="#14253b",
                    highlightbackground="#60d8b0",
                    highlightthickness=2,
                )
                for child in card.winfo_children():
                    try:
                        if isinstance(child, tk.Frame):
                            child.configure(bg="#1a3049")
                            for grandchild in child.winfo_children():
                                try:
                                    grandchild.configure(bg="#1a3049")
                                except tk.TclError:
                                    pass
                        elif isinstance(child, tk.Label):
                            child.configure(bg="#14253b")
                    except tk.TclError:
                        pass
            else:
                card.configure(
                    bg=COLORS["panel"],
                    highlightbackground=COLORS["border"],
                    highlightthickness=1,
                )
                for child in card.winfo_children():
                    try:
                        if isinstance(child, tk.Frame):
                            child.configure(bg=COLORS["panel_alt"])
                            for grandchild in child.winfo_children():
                                try:
                                    grandchild.configure(bg=COLORS["panel_alt"])
                                except tk.TclError:
                                    pass
                        elif isinstance(child, tk.Label):
                            child.configure(bg=COLORS["panel"])
                    except tk.TclError:
                        pass

    def _start_camera(self, workout: str | None = None) -> None:
        if not POSE_MODEL_PATH.is_file():
            messagebox.showerror(
                "Pose model missing",
                "Run `python bootstrap.py` to install the bundled pose model.",
            )
            return

        workout = workout or self.workout.get()
        if not workout:
            return

        if not ModelRepository().model_exists(workout):
            messagebox.showwarning(
                "Model not trained",
                f"The {workout} model is not trained yet.",
            )
            return

        self._last_spoken_repetitions = 0
        self.stop_button.configure(state="normal")
        self._session = MonitoringSession(workout, user_height_cm=self._height_cm())
        self._session.start()
        self._poll()

    def _poll(self) -> None:
        session = self._session
        if session is None:
            return

        try:
            error = session.errors.get_nowait()
            messagebox.showerror("Monitoring stopped", error)
            self._finish()
            return
        except queue.Empty:
            pass

        if self._session is session and not session._thread.is_alive():
            self._finish(reset_selection=False)
            self.stop_button.configure(state="disabled")
            return

        latest = None
        try:
            while True:
                latest = session.frames.get_nowait()
        except queue.Empty:
            pass

        if latest is not None:
            self._set_video_image(latest.frame_bgr)

            if latest.posture == "Good":
                posture_color = COLORS["success"]
            elif latest.posture in {
                "Ready",
                "Analyzing",
                "No pose detected",
            }:
                posture_color = COLORS["muted"]
            else:
                posture_color = COLORS["warning"]

            self.posture.configure(
                text=latest.posture,
                fg=posture_color,
            )
            if latest.repetitions > self._last_spoken_repetitions:
                self._last_spoken_repetitions = latest.repetitions
                self._speak_posture_once(latest.posture, latest.message)
            self.confidence.configure(
                text=f"Confidence {latest.confidence:.0%}",
            )
            self.feedback.configure(
                text=latest.message,
                fg=posture_color,
            )

            calibration_colors = {
                "good": COLORS["success"],
                "adjust": COLORS["warning"],
                "poor": COLORS["danger"],
                "waiting": COLORS["muted"],
            }
            calibration_labels = {
                "good": "READY",
                "adjust": "ADJUST",
                "poor": "MOVE INTO FRAME",
                "waiting": "WAITING",
            }
            cal_color = calibration_colors.get(latest.calibration_status, COLORS["muted"])
            cal_label = calibration_labels.get(latest.calibration_status, "WAITING")
            self.calibration_title.configure(
                text=f"CAMERA SETUP  •  {cal_label}",
                fg=cal_color,
            )
            self.calibration_score.configure(
                text=f"{latest.calibration_score}%",
                fg=cal_color,
            )
            self.calibration_message.configure(
                text=latest.calibration_message,
                fg=COLORS["muted"],
            )

            self.elapsed.configure(
                text=self._format_time(latest.elapsed_seconds),
            )

        self._poll_job = self.after(30, self._poll)

    def _height_cm(self) -> float:
        try:
            height = float(self.user_height.get())
        except (tk.TclError, ValueError):
            return DEFAULT_USER_HEIGHT_CM
        return height if 100.0 <= height <= 220.0 else DEFAULT_USER_HEIGHT_CM

    def _speak_posture_once(self, label: str, message: str = "") -> None:
        if not self.voice_enabled.get():
            return

        workout = self.workout.get()
        if not workout or label not in WORKOUT_CLASSES.get(workout, []):
            return
        text = label if label == "Good" or not message else f"{label}. {spoken(message)}"

        threading.Thread(
            target=self._speak_text,
            args=(text,),
            daemon=True,
            name="posture-voice",
        ).start()

    @staticmethod
    def _speak_text(text: str) -> None:
        try:
            safe_text = text.replace("'", "''")
            command = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$s.Rate = 0; "
                "$s.Volume = 100; "
                "$s.Speak('" + safe_text + "'); "
                "$s.Dispose()"
            )

            no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            candidates = [
                Path(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"),
                Path(r"C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe"),
            ]

            for exe in candidates:
                if exe.is_file():
                    result = subprocess.run(
                        [str(exe), "-NoProfile", "-NonInteractive", "-Command", command],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=15,
                        check=False,
                        creationflags=no_window,
                    )
                    if result.returncode == 0:
                        return

            subprocess.run(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                check=False,
                creationflags=no_window,
            )
        except Exception:
            pass

    def _set_video_image(self, frame_bgr: object) -> None:
        array = frame_bgr
        image = Image.fromarray(array[:, :, ::-1])

        width = max(600, self.video.winfo_width() - 2)
        height = max(400, self.video.winfo_height() - 2)
        image.thumbnail((width, height), Image.Resampling.LANCZOS)

        canvas = Image.new("RGB", (width, height), VIDEO_BACKGROUND)
        x = (width - image.width) // 2
        y = (height - image.height) // 2
        canvas.paste(image, (x, y))

        self._photo = ImageTk.PhotoImage(canvas)
        self.video.configure(image=self._photo, text="")

    def _finish(self, reset_selection: bool = True) -> None:
        self._cancel_poll()

        session = self._session
        self._session = None

        if session is not None:
            session.stop()

        self.stop_button.configure(state="disabled")

        if reset_selection:
            self.workout.set("")
            self.selected_workout.configure(text="Choose a workout")
            self.hint.configure(text="")
            self.model_status.configure(
                text="Select a workout card to begin.",
                fg=COLORS["muted"],
            )
            self.video.configure(
                image="",
                text="CHOOSE A WORKOUT\n\nSelect a workout above to start the live camera.",
                fg="#8191ad",
            )
            self.posture.configure(text="Waiting", fg=COLORS["primary"])
            self.confidence.configure(text="Confidence 0%")
            self.feedback.configure(
                text="Select a workout to begin live monitoring.",
                fg=COLORS["muted"],
            )
            self.elapsed.configure(text="00:00")
            self.stop_button.configure(state="disabled")

    def _stop_workout(self) -> None:
        if self._session is None:
            return
        self._finish(reset_selection=False)
        self.model_status.configure(
            text="● Workout finished",
            fg=COLORS["success"],
        )
        self.feedback.configure(
            text="Workout stopped. Choose another workout to continue.",
            fg=COLORS["success"],
        )

    def _cancel_poll(self) -> None:
        if self._poll_job:
            try:
                self.after_cancel(self._poll_job)
            except tk.TclError:
                pass
            self._poll_job = None

    @staticmethod
    def _format_time(seconds: float) -> str:
        seconds = max(0, int(seconds))
        return f"{seconds // 60:02d}:{seconds % 60:02d}"

    def _close(self) -> None:
        self._cancel_poll()
        if self._session is not None:
            self._session.stop()
            self._session = None
        self.destroy()


def _crash_log_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "FormGuardAI"
    base.mkdir(parents=True, exist_ok=True)
    return base / "error.log"


def _ensure_standard_streams() -> None:
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def _selftest(report_path: str) -> int:
    import traceback

    import numpy as np

    lines: list[str] = []
    try:
        from workout_monitor.features import FEATURE_NAMES
        from workout_monitor.ml import WINDOW_WORKOUTS, WorkoutPredictor
        from workout_monitor.pose import PoseDetector

        lines.append(f"app folder: {PROJECT_ROOT}")
        problems = _check_resources()
        lines.extend(f"UNREADABLE: {problem}" for problem in problems)
        if problems:
            raise RuntimeError(f"{len(problems)} required file(s) cannot be read")
        lines.append("files: all icons, models and the pose model are readable")

        app = LiveMonitorApp()
        app.update()
        app.destroy()
        lines.append("gui: ok")

        rng = np.random.default_rng(0)
        for workout in WORKOUT_CLASSES:
            predictor = WorkoutPredictor(workout)
            if workout in WINDOW_WORKOUTS:
                label = predictor.predict_window(
                    rng.normal(0, 0.3, (12, len(FEATURE_NAMES))).astype(np.float32), np.arange(12) / 10.0
                )[0]
            elif predictor.feature_strategy == "squat_rep_aggregate":
                label = predictor.predict_repetition(
                    rng.normal(0, 0.3, (7, len(FEATURE_NAMES))).astype(np.float32)
                )[0]
            else:
                label = predictor.predict(rng.normal(0, 0.3, len(FEATURE_NAMES)).astype(np.float32))[0]
            lines.append(f"model: {workout} ({predictor.feature_strategy}) -> {label}")

        import cv2

        with PoseDetector(POSE_MODEL_PATH) as detector:
            found = detector.detect(np.zeros((480, 640, 3), np.uint8), 0).found
        lines.append(f"pose model + opencv: ok (blank frame found={found})")
        lines.append("SELFTEST PASSED")
        status = 0
    except Exception:
        lines.append("SELFTEST FAILED")
        lines.append(traceback.format_exc())
        status = 1
    Path(report_path).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


def _check_resources() -> list[str]:
    required: list[tuple[str, Path]] = [("pose model", POSE_MODEL_PATH)]
    for name in WORKOUT_CLASSES:
        required.append((f"{name} icon", PROJECT_ROOT / "workout_icons" / (name.lower().replace(" ", "_") + ".png")))
    for name in WORKOUT_CLASSES:
        for key in ("model", "encoder", "metadata"):
            required.append((f"{name} {key}", model_paths(name)[key]))
    problems = []
    for label, path in required:
        try:
            with open(path, "rb") as handle:
                handle.read(1)
        except OSError as exc:
            problems.append(f"{label}: {path}  ({type(exc).__name__}: {exc.strerror or exc})")
    return problems


def _report_problem(title: str, message: str) -> None:
    try:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(title, message, parent=root)
        root.destroy()
    except Exception:
        pass


def main() -> None:
    _ensure_standard_streams()
    if "--selftest" in sys.argv:
        index = sys.argv.index("--selftest") + 1
        report = sys.argv[index] if index < len(sys.argv) else "selftest.txt"
        raise SystemExit(_selftest(report))
    log = _crash_log_path()
    try:
        app = LiveMonitorApp()
        problems = _check_resources()
        if problems:
            log.write_text("Unreadable files:\n" + "\n".join(problems) + "\n", encoding="utf-8")
            shown = "\n".join(f"  - {line}" for line in problems[:6])
            more = f"\n  ...and {len(problems) - 6} more" if len(problems) > 6 else ""
            app.after(
                400,
                lambda: messagebox.showwarning(
                    "Some app files are missing or unreadable",
                    f"FormGuard AI cannot read these files:\n\n{shown}{more}\n\n"
                    f"App folder: {PROJECT_ROOT}\n\n"
                    "To fix it: delete this folder, then extract the WHOLE zip again "
                    "(right-click > Extract All; do not run the app from inside the zip). "
                    "If you use antivirus, allow the FormGuardAI folder.\n\n"
                    f"Details were saved to {log}",
                    parent=app,
                ),
            )
        app.mainloop()
    except Exception as exc:
        import traceback

        try:
            log.write_text(traceback.format_exc(), encoding="utf-8")
        except OSError:
            pass
        _report_problem(
            "FormGuard AI could not start",
            f"{type(exc).__name__}: {exc}\n\nApp folder: {PROJECT_ROOT}\nDetails were saved to {log}",
        )
        raise


if __name__ == "__main__":
    main()
