# Living Portrait Studio

An animated ASCII portrait for your browser. Pick any photo; the tool detects its face and eyes, converts it to ASCII characters, and animates it. The eyes follow your mouse.

## Project layout

```text
Living-Portrait-Studio/
├── index.html                   Entry page
├── css/main.css                 Full-screen layout
├── js/portrait-data.js          Generated portrait data (created by the generator)
├── js/portrait-animation.js     Animation engine (rendering, eye tracking, zoom)
└── tools/
    ├── generate_portrait_data.py   Converts a photo into portrait-data.js
    └── portrait_studio_gui.py      Windows GUI: pick photo, generate, open browser
```

## Setup (Windows)

1. Install Python 3.12 from python.org, ticking "Add python.exe to PATH" and "py launcher".
2. In PowerShell, inside the project folder, run:

```powershell
py -3.12 -m pip install Pillow numpy opencv-python
```

## Generate a portrait

```powershell
py -3.12 tools\portrait_studio_gui.py
```

1. Click **Browse...** and choose a front-facing photo (PNG or JPG).
2. Click **Generate Portrait**.
3. When the log says *Done*, `index.html` opens in your browser.

You can also generate from the command line:

```powershell
py -3.12 tools\generate_portrait_data.py "C:\path\to\photo.jpg"
```

## Notes

- The face, eyes and hair are detected from your photo, so the eyes track the cursor on the photo's own eyes.
- If no face is found, the generator stops with a message. Use a clearer, front-facing photo.
- Eye size is scaled from the detected face width.

## License

No license has been specified yet.
