# DownBad Atlas

A DayZ map builder for Windows. Choose the land, let Atlas lay out roads and flat building lots (or list your own), reshape it in a 3D view, paint roads, ground and trees from above, and Atlas builds a map mod you can load and walk around on.

Atlas makes the land. Towns and bases are built by people on the lots Atlas prepares, using a DayZ editor. The **Guide** tab inside Atlas walks through everything from first install to publishing.

## Install

1. Download **DownBadAtlas-Setup.exe** from the [latest release](https://github.com/Downbad-DayZ/downbad-atlas/releases/latest).
2. Run it. Windows may show "Windows protected your PC" because the installer is not code-signed: click **More info**, then **Run anyway**.
3. Start **DownBad Atlas** from the desktop icon or Start menu. Windows asks for administrator permission each time; Atlas needs it to see the DayZ Tools work drive.

Atlas opens as a tab in your usual browser, at `http://127.0.0.1:8765`. Closing the tab does not close Atlas: use the **Quit** button in the top bar to close it completely. Starting Atlas again while it is running just opens the tab again.

## What you need

Atlas checks these for you. Open **Settings** to see what is still missing.

- Windows 10 or 11 (64-bit)
- **DayZ**, installed from Steam
- **DayZ Tools**, free on Steam (Library, switch the filter to Tools)
- In DayZ Tools: the **work drive (P:) mounted**, and **Extract Game Data** run once

## Where your work is kept

Everything Atlas writes (maps, settings, asset library, output) goes in `C:\DownBadAtlas`. Uninstalling Atlas leaves that folder alone. To keep it somewhere else, put the folder path in a text file called `data_folder.txt` next to `DownBadAtlas.exe`.

Map projects for DayZ Tools are written to `P:\DownBadAtlas\<map>`.

## Using other people's mods

Atlas can place models from mods installed on your PC. By default the finished map loads those mods alongside it. Settings has a switch to copy the models into the map's own mod instead, so players load a single mod. **Only switch that on for mods you made or have the author's permission to repack.** You are responsible for permissions on anything you publish.

## Signing, server mission and fast packing

- **Signing.** Atlas signs each build with a key made in your name and puts the public .bikey in the mod's Keys folder. The private key lives in `C:\DownBadAtlas\keys`. Back it up and never share it.
- **Server mission.** Each build writes a full server mission to `output\Missions\dayzOffline.<map>`: player spawns, vehicles, infected, animals and loot zones made for your map, with Bohemia's standard loot tables (from your DayZ Server install, or downloaded from Bohemia's public repository; licensed ADPL-SA). Its README explains how to install it and how to export building positions so loot spawns.
- **Fast packing.** Ground pictures are converted once and reused; an update converts only what changed. Switch it off in Settings to use the standard DayZ Tools packer.

## Optional: Anthropic API key

Without a key, Atlas reads counts and simple wording from your map description. With your own Anthropic API key (Settings), it understands detailed descriptions. The key is stored only in `settings.json` in your data folder and is sent only to Anthropic.

## Updates

When a newer version is released, a notice with a download link appears in the top bar. Install the new version over the old one; your maps are kept.

## If something goes wrong

- A build stops: the build log is in your output folder as `build_log.txt`.
- Atlas does not open: look at `C:\DownBadAtlas\atlas_log.txt`.

## For developers

Atlas is Python (numpy and Pillow) with a browser-based screen.

- Run from source: `Run from source.bat`, or `python -m atlas`. Run this way, Atlas keeps its data in the repository folder.
- Release a version: set `VERSION` in `atlas/pipeline.py`, commit, then push a tag with the same number (for example `v1.0`). The GitHub workflow builds the program with PyInstaller, starts it to check it answers, builds the installer with Inno Setup, and publishes it as a release.

## Credits

Not affiliated with Bohemia Interactive a.s. See `THIRD-PARTY-NOTICES.txt` for the open-source and open-data sources Atlas uses.
