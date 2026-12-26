#!/usr/bin/env python3
"""
Send a 16-bit PCM WAV file to the ESP32-S3 over USB serial.
Install dependency: python -m pip install pyserial

Usage:
  python play_kalyani.py COM5 "kalyani(1).wav"

Replace COM5 with the port shown in Arduino IDE > Tools > Port.
Close Arduino Serial Monitor before running this script.
"""

import sys
import time
import wave
import serial

BAUD = 921600
CHUNK_SAMPLES = 2048
ACK_TIMEOUT = 5.0

def read_line(ser, timeout_seconds):
    deadline = time.time() + timeout_seconds
    line = bytearray()
    while time.time() < deadline:
        b = ser.read(1)
        if b:
            if b == b"\n":
                return line.decode("utf-8", errors="replace").strip()
            line.extend(b)
    raise TimeoutError("Timed out waiting for ESP32 response.")

def main():
    if len(sys.argv) != 3:
        print('Usage: python play_kalyani.py COM5 "kalyani(1).wav"')
        raise SystemExit(2)

    port_name, wav_path = sys.argv[1], sys.argv[2]

    with wave.open(wav_path, "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        compression = wav.getcomptype()

        if channels != 1 or width != 2 or rate != 22050 or compression != "NONE":
            raise SystemExit(
                "This sketch expects mono, 16-bit, 22050 Hz, uncompressed PCM WAV. "
                f"Your file is: channels={channels}, sample_width={width}, "
                f"rate={rate}, compression={compression}"
            )

        total_frames = wav.getnframes()
        duration = total_frames / rate
        print(f"File: {wav_path}")
        print(f"Duration: {duration:.1f} seconds")
        print(f"Opening {port_name} at {BAUD} baud...")

        with serial.Serial(port_name, BAUD, timeout=0.2, write_timeout=5) as ser:
            # Opening a serial port can reset many ESP32 boards.
            time.sleep(2.5)
            # Do NOT clear the input buffer here: the ESP32 may already
            # have printed READY during its boot, and clearing would discard it.

            print("Waiting for ESP32...")
            deadline = time.time() + 15
            ready = False
            while time.time() < deadline:
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line == "READY":
                    ready = True
                    break
            if not ready:
                raise TimeoutError(
                    "ESP32 did not send READY. Check the selected COM port, "
                    "upload the .ino sketch, and close Arduino Serial Monitor."
                )

            sent_frames = 0
            start = time.time()
            print("Playing. Keep the USB cable connected.")

            while True:
                raw = wav.readframes(CHUNK_SAMPLES)
                if not raw:
                    break

                count = len(raw) // 2
                # 2-byte little-endian sample count followed by raw PCM samples.
                packet = bytes((count & 0xFF, (count >> 8) & 0xFF)) + raw
                ser.write(packet)
                ser.flush()

                response = read_line(ser, ACK_TIMEOUT)
                if response != "OK":
                    raise RuntimeError(f"Unexpected ESP32 response: {response!r}")

                sent_frames += count
                percent = sent_frames * 100 / total_frames
                print(f"\rSent {percent:5.1f}%", end="", flush=True)

            # Zero sample count tells the ESP32 the song is finished.
            ser.write(b"\x00\x00")
            ser.flush()
            response = read_line(ser, ACK_TIMEOUT)
            print(f"\nESP32 response: {response}")
            print(f"Finished in {time.time() - start:.1f} seconds.")

if __name__ == "__main__":
    main()
