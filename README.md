# Audio Editor Tool

Audio Editor Tool makes a short edit of a song. You select clips of the song. The tool joins the clips on the beat with smooth transitions and transition effects.

![Editor window](docs/screenshot.png)

## Requirements

- [uv](https://docs.astral.sh/uv/). uv also installs Python.
- [Git](https://git-scm.com/).
- [ffmpeg](https://ffmpeg.org/). You must have ffmpeg to open and save MP3 and M4A files. WAV, FLAC, and OGG files do not need ffmpeg.
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) (optional). You must have yt-dlp to download audio from YouTube and other video sites.

## Install on Windows

1. Open PowerShell.
2. Install uv:

   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

3. Install Git:

   ```powershell
   winget install -e --id Git.Git
   ```

4. Install ffmpeg:

   ```powershell
   winget install -e --id Gyan.FFmpeg
   ```

5. Optional: install yt-dlp. This command also installs Deno, which yt-dlp must have for YouTube:

   ```powershell
   winget install -e --id yt-dlp.yt-dlp
   ```

6. Close PowerShell. Then open a new PowerShell window.
7. Download the tool and its dependencies:

   ```powershell
   cd $HOME\Documents
   git clone https://github.com/oskarsselis/audio-editor-tool.git
   cd audio-editor-tool
   uv sync
   ```

## Install on macOS and Linux

1. Install uv, Git, and ffmpeg with the package manager of your system.
2. Download the tool and its dependencies:

   ```bash
   git clone https://github.com/oskarsselis/audio-editor-tool.git
   cd audio-editor-tool
   uv sync
   ```

## Start the editor

- On Windows, double-click `Start-Audio-Editor.bat` in the tool folder. The console window closes after 1 to 2 seconds.
- On all systems, run this command in the tool folder:

  ```bash
  uv run audio-editor-tool-gui
  ```

The editor opens in its own window. To stop the editor, close the window.

## Make an edit

1. Click **Open audio** and select a song. The tool finds the beats, the bars, and the sections of the song.
2. Add clips. Drag on the waveform, or click **+ Add clip**. A new clip starts at the playhead.
3. Adjust each clip. Drag the clip edges, type the start and end times, or use **Start here** and **End here** while you listen.
4. Set the transition between each pair of clips.
5. Set the fades and the master volume.
6. Click **Render preview**. Listen to the result.
7. Select the output folder and the file format. Click **Save**.
8. To keep the clips and the settings for a later time, click **Save project**.

## Editor settings

| Setting | Function |
|---|---|
| **Open project**, **Save project**, **Save as** | A project file (`.aetproj`) contains the song, the clips, and all the settings. **Save as** saves the project to a new file. You can also drop a project file on the editor window. |
| **Undo** ↶, **Redo** ↷ | Cancels the last change, or does it again. The editor keeps the last 20 changes. |
| **Keys** | **Space** starts or stops the player that you clicked last: the song or the result. **I** and **O** set the start and the end of the selected clip at the playhead. **+**, **−**, and **0** zoom in, zoom out, and show the full song. **Delete** removes the selected clip. **Ctrl+Z** and **Ctrl+Y** undo and redo. **Ctrl+S** saves the project. |
| **Zoom** | Turn the mouse wheel on the waveform to zoom, or use **−**, **+**, and **Fit**. Hold Shift and turn the wheel, or use the scroll bar, to move along the song. The smallest view shows 2 seconds. |
| **Start here**, **End here** | Sets the start or the end of the selected clip at the playhead. If no clip is selected, **Start here** adds a clip at the playhead. |
| **Download** | Downloads the audio of a video page, for example a YouTube video, as an MP3 or WAV file. Paste the URL, select the folder and the format, and click **Download**. The tool can open the file in the editor after the download. Download only audio that you have the right to use. |
| **Snap** | Moves the clip edges to the nearest bar line, to the nearest beat, or to no grid (**Off**). |
| **Sections** | The letters above the waveform show the song sections. The same letter shows similar music. |
| **Clip buttons** | ▶ plays the clip one time. ⟳ plays the clip again and again. ↑ and ↓ change the play order. **+** adds a clip after the clip. ✕ removes the clip. |
| **Vol** | Changes the volume of one clip, in dB. 0 dB is the original volume. |
| **Transition preset** | Sets the blend and the effects with one selection. A new transition uses **None (plain cut)**: no blend and no effects. |
| **Blend** | **Cut**: the next clip starts directly, without a blend. **Crossfade**: a short fade into the first beat of the next clip. **DJ bass swap**: the high frequencies blend, and the bass changes on the beat. **Overlay**: the next clip starts under the end of the previous clip. |
| **Length** | The length of the blend, in beats. 4 beats are 1 bar. |
| **Effects** | **Riser**: a noise sound that increases into the next clip. **Swell**: a reverse reverb into the next clip. **Echo**: echoes of the last beat of the previous clip. **Reverb tail**: the last beat of the previous clip continues in a reverb. **Sweep**: removes the bass before the transition. **Filter fade**: the previous clip becomes muffled before the transition. **Tape stop**: the previous clip slows down to a stop. **Stutter**: shorter and shorter repeats of the previous clip go into the transition. **Gap**: a short silence before the next clip. |
| **⚙ Adjust** | Shows the settings of the blend and of each selected effect, for example the length, the volume, the number of echoes, or the filter frequency. **Reset the effect settings** sets the default values again. |
| **FX vol** | The volume of the effects, in percent. 100 % is the normal volume. |
| **Fade in**, **Fade out** | Select the checkbox to fade the start or the end of the output. Type the fade length in seconds. Type the volume where the fade-in starts or where the fade-out stops, in percent: 0 % is silent, 100 % is the full volume. If **Fade out** is off, the output stops at the end of the last clip. |
| **Master volume** | Changes the volume of the full output, in dB. A limiter prevents clipping. |
| **⟳** (result) | Plays the result again and again. |
| **Save to** | The output folder. Click **Browse** to select a folder, or type the path. The tool does not overwrite a file. It adds a number to the new file name. |

## Command line

The command line makes an edit without the editor window.

Show the sections of a song, to help you select the clips:

```bash
uv run audio-editor-tool song.mp3 --analyze
```

Make an edit from two clips, with echo and swell effects and a fade-out:

```bash
uv run audio-editor-tool song.mp3 -p 0:30-1:00,2:00-2:30 --fx echo,swell --end fade
```

Download the audio of a video page as an MP3 file into the `Music` folder:

```bash
uv run audio-editor-tool-download "URL" -o ~/Music -f mp3
```

To see all the options, run `uv run audio-editor-tool --help` or `uv run audio-editor-tool-download --help`.

## Troubleshooting

| Problem | Solution |
|---|---|
| PowerShell does not find `uv`, `git`, or `ffmpeg`. | Open a new PowerShell window. If the problem continues, restart the computer. |
| PowerShell does not find `winget`. | Install **App Installer** from the Microsoft Store. |
| On Windows, the editor opens in the web browser, not in its own window. | Install the Microsoft Edge WebView2 Runtime. |
| **Browse** does not open a folder dialog. | Type the folder path in **Save to**. |
| The tool cannot save an MP3 file. | Install ffmpeg. Then start the editor again. |
| **Download** shows that yt-dlp is not installed. | Install yt-dlp. Then start the editor again. |
| **Download** shows that YouTube refused the download. | Update yt-dlp with `winget upgrade yt-dlp.yt-dlp`. Then try again. |

## Update

Run these commands in the tool folder:

```bash
git pull
uv sync
```

## Tests

```bash
uv run pytest
```

## Limits

- The tool gives the best results with a constant tempo and 4/4 time.
- The tool does not recognize lyrics. Listen to the preview to find cut vocal lines.
- All clips in one edit come from one song.

## License

MIT
