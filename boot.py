"""
Boot configuration for Pong Q-Learning

Filesystem is always writable (training mode enabled by default).
"""
# import storage

# Uncomment below to enable filesystem writes from CircuitPython code
# Note: This makes the CIRCUITPY drive read-only from your PC
# storage.remount("/", readonly=False)
# print("BOOT: Filesystem writable")

print("BOOT: Dev mode (no filesystem writes)")
