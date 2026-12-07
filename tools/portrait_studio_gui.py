# Living Portrait Studio - Desktop GUI
# Lets you pick a picture, runs the generator, then opens index.html in the browser.
# Run: python tools/portrait_studio_gui.py
"""
Simple GUI to pick a portrait picture from your PC and generate portrait-data.js.

Run:  python tools/portrait_studio_gui.py
"""
import os
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(HERE)
BUILD_SCRIPT = os.path.join(HERE, 'generate_portrait_data.py')
DEFAULT_OUT = os.path.join(PROJECT_DIR, 'js', 'portrait-data.js')
PREVIEW_DIR = os.path.join(HERE, 'previews')


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Living Portrait Studio')
        self.geometry('640x430')
        self.minsize(560, 400)
        self.image_path = tk.StringVar()
        self.out_path = tk.StringVar(value=DEFAULT_OUT)
        self.make_preview = tk.BooleanVar(value=True)
        self._build_ui()

    def _build_ui(self):
        pad = {'padx': 12, 'pady': 6}

        tk.Label(self, text='1. Choose your portrait picture (PNG / JPG)',
                 font=('Segoe UI', 11, 'bold')).pack(anchor='w', **pad)
        row1 = tk.Frame(self)
        row1.pack(fill='x', padx=12)
        tk.Entry(row1, textvariable=self.image_path).pack(side='left', fill='x', expand=True)
        tk.Button(row1, text='Browse...', width=12, command=self.pick_image).pack(side='left', padx=(8, 0))

        tk.Label(self, text='2. Where to save portrait-data.js',
                 font=('Segoe UI', 11, 'bold')).pack(anchor='w', **pad)
        row2 = tk.Frame(self)
        row2.pack(fill='x', padx=12)
        tk.Entry(row2, textvariable=self.out_path).pack(side='left', fill='x', expand=True)
        tk.Button(row2, text='Change...', width=12, command=self.pick_output).pack(side='left', padx=(8, 0))

        tk.Checkbutton(self, text='Also save preview images to tools/previews',
                       variable=self.make_preview).pack(anchor='w', **pad)

        self.generate_btn = tk.Button(self, text='3. Generate Portrait', font=('Segoe UI', 11, 'bold'),
                                      bg='#2b6cb0', fg='white', height=2, command=self.generate)
        self.generate_btn.pack(fill='x', padx=12, pady=10)

        self.progress = ttk.Progressbar(self, mode='indeterminate')
        self.progress.pack(fill='x', padx=12)

        tk.Label(self, text='Log', font=('Segoe UI', 9, 'bold')).pack(anchor='w', padx=12, pady=(10, 0))
        self.log = tk.Text(self, height=8, state='disabled', wrap='word')
        self.log.pack(fill='both', expand=True, padx=12, pady=(0, 12))

    def write_log(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', text + '\n')
        self.log.see('end')
        self.log.configure(state='disabled')

    def pick_image(self):
        path = filedialog.askopenfilename(
            title='Choose a portrait picture',
            filetypes=[('Images', '*.png *.jpg *.jpeg *.bmp *.webp'), ('All files', '*.*')])
        if path:
            self.image_path.set(path)

    def pick_output(self):
        path = filedialog.asksaveasfilename(
            title='Save portrait-data.js as', defaultextension='.js',
            initialfile='portrait-data.js', filetypes=[('JavaScript', '*.js')])
        if path:
            self.out_path.set(path)

    def generate(self):
        image = self.image_path.get().strip()
        out = self.out_path.get().strip()
        if not image or not os.path.isfile(image):
            messagebox.showerror('Missing picture', 'Please choose a valid picture file first.')
            return
        if not out:
            messagebox.showerror('Missing output', 'Please choose where to save portrait-data.js.')
            return
        self.generate_btn.configure(state='disabled')
        self.progress.start(12)
        self.write_log(f'Generating from: {image}')
        threading.Thread(target=self._run, args=(image, out), daemon=True).start()

    def _run(self, image, out):
        cmd = [sys.executable, BUILD_SCRIPT, image, '--out', out]
        if self.make_preview.get():
            cmd += ['--preview-dir', PREVIEW_DIR]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            output = (result.stdout or '') + (result.stderr or '')
            ok = result.returncode == 0
        except Exception as exc:  # noqa: BLE001
            output, ok = str(exc), False
        self.after(0, self._done, ok, output, out)

    def _done(self, ok, output, out):
        self.progress.stop()
        self.generate_btn.configure(state='normal')
        self.write_log(output.strip())
        if ok:
            self.write_log(f'Done! Saved to: {out}')
            self.write_log('Opening index.html in your browser...')
            try:
                os.startfile(os.path.join(PROJECT_DIR, 'index.html'))  # Windows default browser
            except Exception as exc:  # noqa: BLE001
                self.write_log(f'Could not open browser automatically: {exc}')
        else:
            messagebox.showerror('Failed', 'Generation failed. See the log for details.\n\n'
                                 'Most common fix: run  pip install Pillow numpy opencv-python')


if __name__ == '__main__':
    App().mainloop()
