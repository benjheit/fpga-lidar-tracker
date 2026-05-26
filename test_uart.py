import serial
import time

# Open COM4 at 115200 baud
ser = serial.Serial('COM4', 115200, timeout=1)
print("Connected. Reading bytes...")

for i in range(20):
    byte = ser.read(1)
    if byte:
        print(f"Byte: 0x{byte.hex().upper()}")
    time.sleep(0.1)

ser.close()
print("Done.")