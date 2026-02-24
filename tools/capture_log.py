"""
Serial Log Capture Tool for Q-Learning Pong Experiments

Captures serial output from Adafruit CLUE to timestamped log files.
Auto-reconnects when device disconnects.

Usage:
    python tools/capture_log.py COM3
    python tools/capture_log.py COM3 --name "experiment-name"

Output:
    logs/YYYY-MM-DD_HHMMSS_experiment-name.log
"""
import serial
import serial.tools.list_ports
import sys
import os
import time
from datetime import datetime


def find_clue_port():
    """Auto-detect CLUE serial port."""
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if 'USB' in port.description or 'Serial' in port.description:
            return port.device
    return None


def create_log_file(name):
    """Create timestamped log file."""
    log_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    if name:
        filename = f"{timestamp}_{name}.log"
    else:
        filename = f"{timestamp}.log"

    filepath = os.path.join(log_dir, filename)
    return filepath


def capture(port, name=None, baud=115200):
    """Capture serial output to log file with auto-reconnect."""
    log_path = create_log_file(name)
    print(f"Logging to: {log_path}")
    print(f"Port: {port} @ {baud}")
    print("Press Ctrl+C to stop")
    print("-" * 40)

    with open(log_path, 'w', encoding='utf-8') as log_file:
        # Write header
        log_file.write(f"# Log captured: {datetime.now().isoformat()}\n")
        log_file.write(f"# Port: {port}\n")
        if name:
            log_file.write(f"# Experiment: {name}\n")
        log_file.write(f"#\n")
        log_file.flush()

        while True:
            try:
                ser = serial.Serial(port, baud, timeout=1)
                print(f"[Connected to {port}]")
                log_file.write(f"# [Connected at {datetime.now().isoformat()}]\n")
                log_file.flush()

                while True:
                    line = ser.readline()
                    if line:
                        text = line.decode('utf-8', errors='replace').rstrip()
                        print(text)
                        log_file.write(text + '\n')
                        log_file.flush()

            except serial.SerialException:
                print(f"[Disconnected - waiting for reconnect...]")
                log_file.write(f"# [Disconnected at {datetime.now().isoformat()}]\n")
                log_file.flush()
                time.sleep(1)

            except KeyboardInterrupt:
                print("\n[Capture stopped]")
                log_file.write(f"# [Stopped at {datetime.now().isoformat()}]\n")
                break

    print(f"\nLog saved to: {log_path}")


if __name__ == '__main__':
    # Parse args
    port = sys.argv[1] if len(sys.argv) > 1 else None
    name = None

    for i, arg in enumerate(sys.argv):
        if arg == '--name' and i + 1 < len(sys.argv):
            name = sys.argv[i + 1]

    # Auto-detect port if not specified
    if not port:
        port = find_clue_port()
        if not port:
            print("No serial port found. Available ports:")
            for p in serial.tools.list_ports.comports():
                print(f"  {p.device}: {p.description}")
            sys.exit(1)

    capture(port, name)
