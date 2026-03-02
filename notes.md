to prompt:

Ask it to review changes to boot
Ask it how it does the metadata - doesn't seem to be conventional

while ($true) { python -m serial.tools.miniterm COM3 115200; Start-Sleep -Seconds 1 }

import profile_test

problem with writable:

When the physical pin is connected to ground, it returns False. The readonly argument in boot.py is set to the value of the pin. When the value=True, the CIRCUITPY drive is read-only to CircuitPython (and writable by your computer). When the value=False, the CIRCUITPY drive is writable by CircuitPython (an read-only by your computer).

Get-WmiObject Win32_SerialPort | Select-Object Name,Description

python tools/capture_log.py COM5 --name "testing"