# Set up Floorplan

Status: Implemented. Implementation commit: Pending.

Install Floorplan through the Codex CLI. Save the first-map prompt and local workflow in docs/floorplan.md. Add a local VS Code task that starts the generated map server or points to the guide if the map is missing. Verify plugin installation and task behavior. Generate the project map from a fresh Codex session using the saved prompt.

Verified Floorplan 0.11.0 is installed and enabled. The task gives a guide pointer before map generation and launches Node with the expected arguments when a server script is present. The project map will be generated from the saved prompt in the restarted Codex session.
