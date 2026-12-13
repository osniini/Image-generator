"""Desktop image generator. Launch with: uv run python src/gui.py"""

import queue
import re
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, messagebox, ttk
from datetime import datetime

from PIL import Image, ImageDraw, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ImageGenerator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image generator")
        self.geometry("1180x850")
        self.minsize(940, 850)
        self.setup_theme()
        self.process = None
        self.events = queue.Queue()
        self.model = tk.StringVar()
        self.color = tk.StringVar(value="#665c4d")
        self.use_color = tk.BooleanVar(value=True)
        self.count = tk.StringVar(value="4")
        self.steps = tk.StringVar(value="50")
        self.cfg = tk.StringVar(value="1.0")
        self.seed = tk.StringVar(value="42")
        self.evolution = tk.BooleanVar()
        self.status = tk.StringVar(value="Select a model to begin.")

        header = ttk.Frame(self, style="App.TFrame", padding=(28, 24, 28, 20))
        header.pack(fill="x")
        ttk.Label(header, text="Image studio", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="A little noise. Something new.", style="Subtitle.TLabel").pack(side="left", padx=20)

        body = ttk.Frame(self, style="App.TFrame", padding=(24, 0, 24, 24))
        body.pack(fill="both", expand=True)
        panel = ttk.Frame(body, style="Card.TFrame", padding=20)
        panel.pack(side="left", fill="y", padx=(0, 20))
        panel.columnconfigure(0, weight=1)
        panel.columnconfigure(1, weight=1)
        ttk.Label(panel, text="Create", style="Heading.TLabel").grid(
            row=0, column=0, columnspan=2, sticky="w", pady=(0, 14))
        ttk.Label(panel, text="MODEL", style="Caption.TLabel").grid(row=1, column=0, sticky="w")
        self.models_box = ttk.Combobox(panel, textvariable=self.model, state="readonly", width=28)
        self.models_box.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 6))
        self.models_box.bind("<<ComboboxSelected>>", self.select_model)
        ttk.Button(panel, text="Refresh models", command=self.refresh_models).grid(
            row=3, column=0, columnspan=2, sticky="ew", pady=(0, 16))
        ttk.Label(panel, text="COLOR", style="Caption.TLabel").grid(row=4, column=0, sticky="w")
        ttk.Checkbutton(panel, text="Use color conditioning", variable=self.use_color).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(6, 8))
        ttk.Entry(panel, textvariable=self.color, width=14).grid(row=6, column=0, sticky="ew", padx=(0, 8))
        self.color_button = ttk.Button(panel, text="Pick color", command=self.pick_color)
        self.color_button.grid(row=6, column=1, sticky="ew")
        ttk.Separator(panel).grid(row=7, column=0, columnspan=2, sticky="ew", pady=16)
        for index, (label, variable) in enumerate([
            ("Images", self.count), ("Sampling steps", self.steps),
            ("Color guidance", self.cfg), ("Seed", self.seed),
        ]):
            row, column = 8 + (index // 2) * 2, index % 2
            ttk.Label(panel, text=label, style="Muted.TLabel").grid(
                row=row, column=column, sticky="w", padx=(0, 10), pady=(0, 6))
            ttk.Entry(panel, textvariable=variable, width=12).grid(
                row=row + 1, column=column, sticky="ew", padx=(0, 10 if column == 0 else 0), pady=(0, 12))
        ttk.Checkbutton(panel, text="Save denoising evolution", variable=self.evolution).grid(
            row=12, column=0, columnspan=2, sticky="w", pady=(0, 12))
        self.generate_button = ttk.Button(panel, text="Generate images", style="Primary.TButton", command=self.generate)
        self.generate_button.grid(row=13, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        self.cancel_button = ttk.Button(panel, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.grid(row=14, column=0, columnspan=2, sticky="ew")
        self.progress = ttk.Progressbar(panel, mode="indeterminate")
        self.progress.grid(row=15, column=0, columnspan=2, sticky="ew", pady=12)
        ttk.Label(panel, textvariable=self.status, style="Muted.TLabel", wraplength=280).grid(
            row=16, column=0, columnspan=2, sticky="w")

        results = ttk.Frame(body, style="App.TFrame")
        results.pack(side="right", fill="both", expand=True)
        preview = ttk.Frame(results, style="Card.TFrame", padding=20)
        preview.pack(fill="both", expand=True)
        view_switch = ttk.Frame(preview)
        view_switch.pack(fill="x", pady=(0, 14))
        view_switch.columnconfigure((0, 1), weight=1, uniform="view")
        self.preview_mode = tk.StringVar(value="Images")
        for column, name in enumerate(("Images", "Evolution")):
            ttk.Radiobutton(view_switch, text=name, value=name, variable=self.preview_mode,
                            style="View.TRadiobutton", command=self.render_images).grid(
                row=0, column=column, sticky="ew", padx=(0, 4) if column == 0 else (4, 0))
        self.images = {}
        self.preview_canvas = tk.Canvas(preview, background="#111111", highlightthickness=0,
                                        width=1, height=1)
        self.preview_canvas.pack(fill="both", expand=True)
        self.preview_canvas.bind("<Configure>", lambda event: self.render_images())
        log_panel = ttk.Frame(results, style="Card.TFrame", padding=(20, 14))
        log_panel.pack(fill="x", pady=(16, 0))
        ttk.Label(log_panel, text="ACTIVITY", style="Caption.TLabel").pack(anchor="w", pady=(0, 10))
        self.log = tk.Text(log_panel, height=5, wrap="word", state="disabled",
                           background="#1c1c1c", foreground="#aaaaaa", insertbackground="#eeeeee",
                           selectbackground="#484848", relief="flat", borderwidth=0,
                           highlightthickness=0, font=("DejaVu Sans Mono", 9), padx=0, pady=0)
        self.log.pack(fill="x")
        self.refresh_models()
        self.after(100, self.poll)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def setup_theme(self):
        background, surface, field = "#111111", "#1c1c1c", "#292929"
        text, muted, accent = "#eeeeee", "#a3a3a3", "#ededed"
        self.configure(background=background)
        self.option_add("*TCombobox*Listbox.background", field)
        self.option_add("*TCombobox*Listbox.foreground", text)
        self.option_add("*TCombobox*Listbox.selectBackground", "#484848")
        self.option_add("*TCombobox*Listbox.selectForeground", text)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=surface, foreground=text, font=("Ubuntu Sans", 11),
                        borderwidth=0, focuscolor=accent)
        style.configure("App.TFrame", background=background)
        style.configure("Title.TLabel", background=background, font=("Ubuntu Sans", 24, "bold"))
        style.configure("Subtitle.TLabel", background=background, foreground=muted)
        style.configure("Heading.TLabel", font=("Ubuntu Sans", 16, "bold"))
        style.configure("Caption.TLabel", foreground=muted, font=("Ubuntu Sans", 9, "bold"))
        style.configure("Muted.TLabel", foreground=muted, font=("Ubuntu Sans", 10))
        style.configure("TSeparator", background="#333333")
        self.theme_images = []

        def rounded(color, outline=None, base=surface):
            # Nine-slice images keep corners rounded as controls grow.
            image = Image.new("RGBA", (128, 128), base)
            ImageDraw.Draw(image).rounded_rectangle((2, 2, 125, 125), radius=36,
                                                    fill=color, outline=outline, width=4)
            photo = ImageTk.PhotoImage(image.resize((32, 32), Image.Resampling.LANCZOS))
            self.theme_images.append(photo)
            return photo

        style.element_create("Rounded.card", "image", rounded(surface, base=background),
                             border=12, sticky="nsew")
        style.layout("Card.TFrame", [("Rounded.card", {"sticky": "nsew"})])

        for name, normal, hover, pressed, foreground in [
            ("TButton", "#303030", "#3e3e3e", "#252525", text),
            ("Primary.TButton", accent, "#ffffff", "#cccccc", "#111111"),
        ]:
            element = name + ".rounded"
            style.element_create(element, "image", rounded(normal),
                                 ("disabled", rounded("#272727")),
                                 ("pressed", rounded(pressed)),
                                 ("focus", rounded(hover, accent)),
                                 ("active", rounded(hover)), border=12, sticky="nsew")
            style.layout(name, [(element, {"sticky": "nsew", "children": [
                ("Button.padding", {"sticky": "nsew", "children": [
                    ("Button.label", {"sticky": "nsew"})]})]})])
            style.configure(name, foreground=foreground, padding=(16, 9), anchor="center")
            style.map(name, foreground=[("disabled", "#666666")], background=[])

        style.element_create("Rounded.field", "image", rounded(field),
                             ("focus", rounded(field, accent)), border=12, sticky="nsew")
        style.layout("TEntry", [("Rounded.field", {"sticky": "nsew", "children": [
            ("Entry.padding", {"sticky": "nsew", "children": [
                ("Entry.textarea", {"sticky": "nsew"})]})]})])
        style.configure("TEntry", padding=(12, 8), insertcolor=text, selectbackground="#484848")
        style.layout("TCombobox", [("Rounded.field", {"sticky": "nsew", "children": [
            ("Combobox.downarrow", {"side": "right", "sticky": "ns"}),
            ("Combobox.padding", {"sticky": "nsew", "children": [
                ("Combobox.textarea", {"sticky": "nsew"})]})]})])
        style.configure("TCombobox", padding=(12, 8), arrowsize=14, arrowcolor=muted)
        style.map("TCombobox", foreground=[("readonly", text)],
                  fieldbackground=[("readonly", field)], background=[("readonly", field)])
        style.configure("TCheckbutton", padding=(0, 5), indicatorbackground=field,
                        indicatorforeground="#111111")
        style.map("TCheckbutton", background=[("active", surface)],
                  indicatorbackground=[("selected", accent), ("active", "#3e3e3e")])
        style.element_create("View.rounded", "image", rounded(field),
                             ("selected", rounded(accent)), ("active", rounded("#3e3e3e")),
                             border=12, sticky="nsew")
        style.layout("View.TRadiobutton", [("View.rounded", {"sticky": "nsew", "children": [
            ("Radiobutton.padding", {"sticky": "nsew", "children": [
                ("Radiobutton.label", {"sticky": "nsew"})]})]})])
        style.configure("View.TRadiobutton", anchor="center", padding=(16, 10),
                        font=("Ubuntu Sans", 11, "bold"))
        style.map("View.TRadiobutton", foreground=[("selected", "#111111"), ("!selected", muted)])
        style.configure("Horizontal.TProgressbar", background=accent, troughcolor=field,
                        borderwidth=0, lightcolor=accent, darkcolor=accent, thickness=4)

    def refresh_models(self):
        model_dir = PROJECT_ROOT / "models"
        model_dir.mkdir(exist_ok=True)
        self.models = {str(path.relative_to(model_dir).with_suffix("")): path
                       for path in sorted(model_dir.rglob("*.pt"))}
        self.models_box["values"] = list(self.models)
        if self.model.get() not in self.models:
            self.model.set(next(iter(self.models), ""))
        self.select_model()

    def select_model(self, event=None):
        self.generate_button.configure(state="normal" if self.models and self.process is None else "disabled")
        self.status.set("Ready. Images are generated at 128 × 128." if self.model.get() in self.models else
                        "Add a 128px EMA model (.pt) to models/, then click Refresh models.")

    def pick_color(self):
        value = self.color.get()
        chosen = colorchooser.askcolor(value if re.fullmatch(r"#[0-9a-fA-F]{6}", value) else None, parent=self)[1]
        if chosen:
            self.color.set(chosen)

    def generate(self):
        if self.process is not None:
            return
        try:
            model_path = self.models[self.model.get()]
            output = PROJECT_ROOT / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f") / "generated.png"
            command = [sys.executable, "-u", str(PROJECT_ROOT / "src/generate.py"),
                       "--checkpoint", str(model_path),
                       "--size", "128", "--count", self.count.get(), "--steps", self.steps.get(),
                       "--seed", self.seed.get(), "--cfg-scale", self.cfg.get(), "--output", str(output)]
            if self.use_color.get():
                command += ["--color", self.color.get()]
            if self.evolution.get():
                command.append("--save-evolution")
            process = subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
        except OSError as exc:
            messagebox.showerror("Cannot generate", str(exc), parent=self)
            return
        self.process = process
        self.cancelled = False
        self.generate_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress.start()
        self.status.set("Generating images…")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        def read_output():
            for line in process.stdout:
                self.events.put(("log", line))
            process.stdout.close()
            self.events.put(("done", (process.wait(), output)))
        threading.Thread(target=read_output, daemon=True).start()

    def poll(self):
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.log.configure(state="normal")
                    self.log.insert("end", value)
                    self.log.see("end")
                    self.log.configure(state="disabled")
                else:
                    code, output = value
                    self.process = None
                    self.progress.stop()
                    self.select_model()
                    self.cancel_button.configure(state="disabled")
                    self.status.set("Cancelled." if self.cancelled else
                                    f"Saved to {output.parent}" if code == 0 else "Generation failed. See log for details.")
                    if code == 0:
                        self.load_images(output)
        except queue.Empty:
            pass
        self.after(100, self.poll)

    def load_images(self, output):
        self.images.clear()
        paths = {"Images": output}
        evolution = sorted(output.parent.glob(output.stem + "_evolution*.png"))
        if evolution:
            paths["Evolution"] = evolution[0]
        for name, path in paths.items():
            with Image.open(path) as image:
                self.images[name] = image.copy()
        self.render_images()

    def render_images(self):
        canvas = self.preview_canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        source = self.images.get(self.preview_mode.get())
        if source is None:
            message = ("Choose a model and generate images." if self.preview_mode.get() == "Images" else
                       "Enable Save denoising evolution before generating.")
            canvas.create_text(width / 2, height / 2, text=message, fill="#a3a3a3",
                               font=("Ubuntu Sans", 11), width=max(1, width - 32), justify="center")
            return
        image = source.copy()
        image.thumbnail((max(1, width - 32), max(1, height - 32)), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image)
        canvas.create_image(width / 2, height / 2, image=self.preview_image, anchor="center")

    def cancel(self):
        if self.process is not None and self.process.poll() is None:
            self.cancelled = True
            self.process.terminate()

    def close(self):
        self.cancel()
        self.destroy()


if __name__ == "__main__":
    ImageGenerator().mainloop()
