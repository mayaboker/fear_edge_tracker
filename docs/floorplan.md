# Floorplan for FEAR Edge Tracker

Floorplan builds a local browser map of the tracker source. Use it to trace replay, camera compensation, Kalman publication, and recovery. Run it on your development workstation with Node.js 18 or newer and Codex signed in.

## Install from a terminal

```bash
codex plugin marketplace add haydenschmitty/floorplan
codex plugin add floorplan@floorplan
codex plugin list -m floorplan
```

## Paste after restarting Codex

Open a new Codex chat for the FEAR Edge Tracker repository. Use execution mode so the plugin can create the map. Paste this prompt:

```text
$floorplan Map the existing FEAR Edge Tracker code. Start at examples/video_demo.py and trace a Car1 frame through replay stride, camera compensation, Kalman publication, the pending inference slot, FEAR tracking, and YOLO recovery. Show both normal replay and debug, the VS Code launch path for the Radxa, and where JSONL diagnostics are written. Use docs/architecture.md for context and verify each connection against the source. Create only the Floorplan map.
```

## Start and use the map

1. After generation, open **Tasks: Run Task** in local VS Code and select **FEAR Edge Tracker: Start Floorplan**. Open the local URL printed in the task terminal. If Floorplan already opened the browser during generation, use that map.
2. Follow the replay path to see how publication and inference run separately. In the **Ask** bar, try “Where is camera compensation applied?” or “What has to happen after YOLO finds the car before tracking resumes?”
3. After code changes, ask Codex to **update the floorplan**. The generated map and server live in the project's `floorplan/` folder.
4. Stop the task from VS Code when you finish. To start the server directly, run `node floorplan/serve.mjs --engine codex` from the project root.

If the task says the map is missing, run the saved prompt first. If the Ask bar cannot find Codex, check that `codex` is on the VS Code terminal's PATH and that you are signed in. [Floorplan’s Codex guide](https://github.com/haydenschmitty/floorplan/blob/main/docs/codex.md)
