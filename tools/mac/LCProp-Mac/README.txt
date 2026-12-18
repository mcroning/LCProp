LCProp for Mac | LC and PR | 18 December 2026

Use an Apple silicon Mac with macOS 14 or newer, internet access and
several GB of free space per copy. The installer downloads its own
Python 3.12.13 and checks the runtime wheels against requirements.txt.
Keep the extracted folder together. No existing Python or Git is needed.

Open Terminal in this folder. For a fresh copy run

  bash ./Install.command

This also works alongside a manual installation or a copy without a
receipt. For an existing installer-managed copy, use its folder path
in place of /path/to/copy below. Keep the quotes around paths with spaces.

  bash ./Install.command --mode update --previous "/path/to/copy"

For another clean installation of the same build, use

  bash ./Install.command --mode reinstall --previous "/path/to/copy"

Reinstall requires the same source pair, display patch, Python and runtime
requirements. Update expects a different build. Both read receipt.json
from the selected copy and leave it intact. Neither imports your data.

Wait for SUCCESS. Double-click “Open LC.command” or “Open PR.command” in the new
folder printed by the installer, under ~/Applications/LCProp-Installations.
Older shortcuts still open the older copy. Keep the new folder in place.
On error, check install.log in the reported folder if created. Never launch
a copy marked INCOMPLETE. Correct the error and repeat the command.

The LCProp d3d4f29 and LaunchPlane a0bf810 sources include the shared
Beam layout. The ZIP also applies a checked startup intensity display
fix to its new LCProp copy. See profile.json for exact revisions and hashes.
No calculation starts during installation.
