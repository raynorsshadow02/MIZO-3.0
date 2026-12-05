# MIZO 3.0 ESP32-S3 Firmware Guide

## Sketch Layout & Canonical Entry Point

| Path | Role | Status |
|---|---|---|
| `firmware/esp32_s3_mizo/esp32_s3_mizo.ino` | **Canonical production firmware** (wake-word standby, continuous VAD conversation, HTTP WAV upload/streaming playback) | **Active / Maintained** |
| `Mizo_Final_Hardware_Code/Mizo_Final_Hardware_Code.ino` | Standalone hardware & I2S diagnostic / button test sketch | Diagnostic utility |
| `Finalll_Mizo_Server_code/Finalll_Mizo_Server_code.ino` | Historical snapshot of earlier server-side sketch | Legacy duplicate (do not flash for production) |

## Hardware Pinout (ESP32-S3 — Do Not Alter)

- **INMP441 I2S MEMS Microphone (`I2S_NUM_0`)**: `SCK=GPIO 4`, `WS=GPIO 5`, `SD=GPIO 6`, `L/R=GND`
- **MAX98357A I2S Class-D DAC (`I2S_NUM_1`)**: `BCLK=GPIO 18`, `LRC=GPIO 21`, `DIN=GPIO 20`
- **BOOT Button**: `GPIO 0`
- **Audio Format**: 16 kHz, 16-bit signed PCM, Mono (`wav_bytes` uploaded and played back; stereo L/R duplicated on MAX98357A)

## Configuration (`secrets.h`)

1. Copy `secrets.h.example` to `secrets.h` in `firmware/esp32_s3_mizo/`.
2. Set `SECRET_WIFI_SSID`, `SECRET_WIFI_PASSWORD`, `SECRET_SERVER_IP`, `SECRET_SERVER_PORT`, and `SECRET_DEVICE_API_KEY` (matching the device key registered in the Mizo backend).
3. Flash `firmware/esp32_s3_mizo/esp32_s3_mizo.ino` with PSRAM enabled (`OPI PSRAM` on ESP32-S3 N8R2/N16R8).
