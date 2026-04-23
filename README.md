(A copy of the user guide in dissertation)

The exact setup and versions used:
- Adafruit CLUE nRF52840 Express with nRF52840
- Installed CircuitPython version: 10.0.3
- Python 3.12.3+
- Python dependencies install through:
  - pip install -r requirements.txt

A step-by-step guide on how to configure the experimental setup:
1. If the CLUE is not configured properly on the system, install the relevant Board Support
Package. A helpful guide can be accessed through this link: https://learn.adafruit.com/adafruit-clue/arduino-support-setup.
1. Plug in and flash the CLUE with the CircuitPython files stored in the clue/ directory,
pasting them at root level.
   - The contents in boot.py should be kept commented out, unless testing the persistence module.
1. Change the condition in config.py to select the experimented condition.
2. Connect the serial capture by running the capture log.py script on the host’s side.
   - Can be run using this command: python tools/capture log.py COMX --name
"name", filling for X and name.
1. Refresh a file/reboot the CLUE.
2. If everything connects properly, the capture script will pick up the initialisation logging
output.
1. Press button A (left button) to begin fast training mode.
2. If in persistence mode, press button B (right button) to save the Q-table.