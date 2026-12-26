/*
 * =================================================================================
 * MIZO 3.0 — ESP32-S3 STANDALONE SONG PLAYER (kalyani.wav)
 * Microcontroller: ESP32-S3 (WROOM-1 / N8R2 / N16R8)
 * Audio Out: MAX98357A I2S Class-D DAC Amplifier + Speaker
 *
 * HARDWARE WIRING (Identical to Mizo_Final_Hardware_Code):
 *   MAX98357A -> ESP32-S3:
 *     VIN  --> 5V (recommended) or 3.3V
 *     GND  --> GND
 *     BCLK --> GPIO 18
 *     LRC  --> GPIO 21
 *     DIN  --> GPIO 20
 *     GAIN --> GND (9dB gain)
 *   BOOT Button --> GPIO 0 (Press to Play / Stop / Replay song)
 * =================================================================================
 */

#include <WiFi.h>
#include <driver/i2s.h>

#if __has_include("secrets.h")
  #include "secrets.h"
#endif

#ifdef SECRET_WIFI_SSID
  const char* WIFI_SSID     = SECRET_WIFI_SSID;
#else
  const char* WIFI_SSID     = "MizoTest";
#endif

#ifdef SECRET_WIFI_PASSWORD
  const char* WIFI_PASSWORD = SECRET_WIFI_PASSWORD;
#else
  const char* WIFI_PASSWORD = "";
#endif

#ifdef SECRET_SERVER_IP
  const char* SONG_SERVER_IP   = SECRET_SERVER_IP;
#else
  const char* SONG_SERVER_IP   = "10.60.84.52";
#endif

const int   SONG_SERVER_PORT = 8001;
const char* SONG_PATH        = "/song.wav";

// I2S Speaker Pins (MAX98357A)
#define I2S_SPK_PORT   I2S_NUM_1
#define I2S_SPK_BCLK   18
#define I2S_SPK_LRC    21
#define I2S_SPK_DIN    20
#define BUTTON_PIN     0

#define DEFAULT_SAMPLE_RATE 22050
#define PLAYBACK_GAIN       1.00f

uint32_t currentSpkSampleRate = DEFAULT_SAMPLE_RATE;
bool isPlaying = false;

void setupI2SSpeaker() {
    i2s_config_t i2s_config = {
        .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX),
        .sample_rate = DEFAULT_SAMPLE_RATE,
        .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
        .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
        .communication_format = i2s_comm_format_t(I2S_COMM_FORMAT_STAND_I2S),
        .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
        .dma_buf_count = 8,
        .dma_buf_len = 1024,
        .use_apll = false,
        .tx_desc_auto_clear = true
    };

    i2s_pin_config_t pin_config = {
        .bck_io_num = I2S_SPK_BCLK,
        .ws_io_num = I2S_SPK_LRC,
        .data_out_num = I2S_SPK_DIN,
        .data_in_num = I2S_PIN_NO_CHANGE
    };

    i2s_driver_install(I2S_SPK_PORT, &i2s_config, 0, NULL);
    i2s_set_pin(I2S_SPK_PORT, &pin_config);
    i2s_zero_dma_buffer(I2S_SPK_PORT);
}

inline int16_t applyGain(int16_t sample, float gain) {
    if (gain == 1.0f) return sample;
    int32_t v = (int32_t)(sample * gain);
    if (v > 32767) v = 32767;
    if (v < -32768) v = -32768;
    return (int16_t)v;
}

bool readHttpLine(WiFiClient& client, String& outLine, unsigned long timeoutMs) {
    outLine = "";
    unsigned long dl = millis() + timeoutMs;
    while ((client.connected() || client.available()) && millis() < dl) {
        if (client.available()) {
            int c = client.read();
            if (c < 0) continue;
            if (c == '\n') return true;
            if (c != '\r') outLine += (char)c;
        } else {
            delay(1);
        }
    }
    return outLine.length() > 0;
}

size_t readExactStream(WiFiClient& client, uint8_t* dst, size_t len, unsigned long timeoutMs) {
    size_t got = 0;
    unsigned long dl = millis() + timeoutMs;
    while (got < len && (client.connected() || client.available()) && millis() < dl) {
        int av = client.available();
        if (av > 0) {
            int chunk = min((int)av, (int)(len - got));
            int r = client.readBytes((char*)(dst + got), chunk);
            if (r > 0) {
                got += (size_t)r;
                dl = millis() + timeoutMs;
            }
        } else {
            delay(2);
        }
    }
    return got;
}

void playSongFromServer() {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("❌ Wi-Fi disconnected! Reconnecting...");
        return;
    }

    isPlaying = true;
    Serial.printf("\n🎵 Connecting to http://%s:%d%s ...\n", SONG_SERVER_IP, SONG_SERVER_PORT, SONG_PATH);

    WiFiClient client;
    if (!client.connect(SONG_SERVER_IP, SONG_SERVER_PORT)) {
        Serial.printf("❌ Could not connect to %s:%d (Make sure song_server.py is running!)\n",
                      SONG_SERVER_IP, SONG_SERVER_PORT);
        isPlaying = false;
        return;
    }
    client.setNoDelay(true);

    client.printf("GET %s HTTP/1.1\r\n", SONG_PATH);
    client.printf("Host: %s:%d\r\n", SONG_SERVER_IP, SONG_SERVER_PORT);
    client.print("Connection: close\r\n\r\n");

    unsigned long waitDl = millis() + 8000;
    while (client.connected() && !client.available() && millis() < waitDl) {
        delay(5);
    }

    String statusLine = "";
    readHttpLine(client, statusLine, 5000);
    statusLine.trim();
    Serial.printf("📥 HTTP: %s\n", statusLine.c_str());

    int statusCode = 0;
    int sp = statusLine.indexOf(' ');
    if (sp > 0) statusCode = statusLine.substring(sp + 1, sp + 4).toInt();

    long contentLength = -1;
    while (client.connected() || client.available()) {
        String line = "";
        if (!readHttpLine(client, line, 5000)) break;
        line.trim();
        if (line.length() == 0) break;
        int colon = line.indexOf(':');
        if (colon > 0) {
            String k = line.substring(0, colon);
            String v = line.substring(colon + 1);
            k.trim(); v.trim(); k.toLowerCase();
            if (k == "content-length") contentLength = v.toInt();
        }
    }

    if (statusCode != 200) {
        Serial.printf("❌ Server returned HTTP %d\n", statusCode);
        client.stop();
        isPlaying = false;
        return;
    }

    uint8_t riffHdr[12];
    if (readExactStream(client, riffHdr, 12, 5000) < 12 ||
        riffHdr[0] != 'R' || riffHdr[1] != 'I' || riffHdr[2] != 'F' || riffHdr[3] != 'F' ||
        riffHdr[8] != 'W' || riffHdr[9] != 'A' || riffHdr[10] != 'V' || riffHdr[11] != 'E') {
        Serial.println("❌ Invalid WAV stream header!");
        client.stop();
        isPlaying = false;
        return;
    }

    bool foundFmt = false, foundData = false;
    uint16_t audioFormat = 0, numChannels = 0, bitsPerSample = 0;
    uint32_t wavSampleRate = 0, wavDataSize = 0;
    uint8_t chunkHdr[8];

    while (!foundData && readExactStream(client, chunkHdr, 8, 5000) == 8) {
        uint32_t chunkSize = (uint32_t)chunkHdr[4]
                           | ((uint32_t)chunkHdr[5] << 8)
                           | ((uint32_t)chunkHdr[6] << 16)
                           | ((uint32_t)chunkHdr[7] << 24);
        if (chunkHdr[0] == 'f' && chunkHdr[1] == 'm' && chunkHdr[2] == 't' && chunkHdr[3] == ' ') {
            if (chunkSize < 16 || chunkSize > 256) break;
            uint8_t fmtBuf[256];
            if (readExactStream(client, fmtBuf, chunkSize, 5000) < chunkSize) break;
            audioFormat   = fmtBuf[0] | (fmtBuf[1] << 8);
            numChannels   = fmtBuf[2] | (fmtBuf[3] << 8);
            wavSampleRate = (uint32_t)fmtBuf[4] | ((uint32_t)fmtBuf[5] << 8)
                          | ((uint32_t)fmtBuf[6] << 16) | ((uint32_t)fmtBuf[7] << 24);
            bitsPerSample = fmtBuf[14] | (fmtBuf[15] << 8);
            foundFmt = true;
            if (chunkSize % 2 != 0) {
                uint8_t pad = 0;
                readExactStream(client, &pad, 1, 1000);
            }
        } else if (chunkHdr[0] == 'd' && chunkHdr[1] == 'a' && chunkHdr[2] == 't' && chunkHdr[3] == 'a') {
            wavDataSize = chunkSize;
            foundData = true;
        } else {
            uint32_t toSkip = chunkSize + (chunkSize % 2);
            uint8_t discardBuf[64];
            while (toSkip > 0) {
                size_t step = min((size_t)toSkip, sizeof(discardBuf));
                if (readExactStream(client, discardBuf, step, 3000) < step) break;
                toSkip -= step;
            }
        }
    }

    if (!foundFmt || !foundData || audioFormat != 1 || bitsPerSample != 16 ||
        (numChannels != 1 && numChannels != 2) || wavSampleRate < 8000 || wavSampleRate > 48000) {
        Serial.println("❌ Unsupported WAV format!");
        client.stop();
        isPlaying = false;
        return;
    }

    if (wavSampleRate != currentSpkSampleRate) {
        i2s_set_sample_rates(I2S_SPK_PORT, wavSampleRate);
        currentSpkSampleRate = wavSampleRate;
    }

    Serial.printf("🔊 Playing kalyani.wav (%u Hz, %u ch, %u bytes PCM). Press BOOT or send 's' to stop.\n",
                  wavSampleRate, numChannels, wavDataSize);

    i2s_zero_dma_buffer(I2S_SPK_PORT);
    size_t targetPrebuffer = 12288;
    if (wavDataSize > 0 && wavDataSize < targetPrebuffer) targetPrebuffer = wavDataSize;
    unsigned long preDl = millis() + 1000;
    while (client.connected() && (size_t)client.available() < targetPrebuffer && millis() < preDl) {
        delay(5);
    }

    static uint8_t audioChunk[2048];
    static int16_t stereoBuffer[2048];
    size_t total_pcm_received = 0;
    uint8_t leftoverBytes[4] = {0, 0, 0, 0};
    int leftoverCount = 0;
    const int frameAlignBytes = (numChannels == 2) ? 4 : 2;
    unsigned long streamWatchdog = millis() + 10000;
    bool stoppedEarly = false;

    while (millis() < streamWatchdog) {
        // Stop shortcut: BOOT button press or 's' over Serial
        if (digitalRead(BUTTON_PIN) == LOW) {
            delay(40);
            if (digitalRead(BUTTON_PIN) == LOW) {
                while (digitalRead(BUTTON_PIN) == LOW) delay(10);
                stoppedEarly = true;
                break;
            }
        }
        if (Serial.available() > 0) {
            char ch = (char)Serial.read();
            if (ch == 's' || ch == 'S') {
                stoppedEarly = true;
                break;
            }
        }

        if (wavDataSize > 0 && total_pcm_received >= wavDataSize) break;

        size_t avail = (size_t)client.available();
        if (avail == 0) {
            if (!client.connected()) break;
            delay(2);
            continue;
        }

        int offset = leftoverCount;
        for (int i = 0; i < leftoverCount; i++) audioChunk[i] = leftoverBytes[i];
        leftoverCount = 0;

        size_t maxNetRead = sizeof(audioChunk) - (size_t)offset;
        if (wavDataSize > 0) {
            size_t remaining = wavDataSize - total_pcm_received;
            if (maxNetRead > remaining) maxNetRead = remaining;
        }
        int toRead = min((int)avail, (int)maxNetRead);
        int readBytes = 0;
        if (toRead > 0) {
            readBytes = client.readBytes((char*)(audioChunk + offset), toRead);
            if (readBytes > 0) total_pcm_received += (size_t)readBytes;
        }

        int totalBytes = offset + readBytes;
        int rem = totalBytes % frameAlignBytes;
        if (rem != 0) {
            for (int i = 0; i < rem; i++) leftoverBytes[i] = audioChunk[totalBytes - rem + i];
            leftoverCount = rem;
            totalBytes -= rem;
        }

        if (totalBytes > 0) {
            int16_t* pcm_samples = (int16_t*)audioChunk;
            int count = totalBytes / sizeof(int16_t);
            size_t out_bytes = 0;
            if (numChannels == 2) {
                int even_count = count - (count % 2);
                for (int i = 0; i < even_count; i++) {
                    stereoBuffer[i] = applyGain(pcm_samples[i], PLAYBACK_GAIN);
                }
                out_bytes = (size_t)even_count * sizeof(int16_t);
            } else {
                for (int i = 0; i < count; i++) {
                    int16_t s = applyGain(pcm_samples[i], PLAYBACK_GAIN);
                    stereoBuffer[2 * i]     = s;
                    stereoBuffer[2 * i + 1] = s;
                }
                out_bytes = (size_t)count * 2 * sizeof(int16_t);
            }

            size_t written_offset = 0;
            const uint8_t* out_ptr = (const uint8_t*)stereoBuffer;
            while (written_offset < out_bytes) {
                size_t bw = 0;
                esp_err_t w_err = i2s_write(
                    I2S_SPK_PORT,
                    out_ptr + written_offset,
                    out_bytes - written_offset,
                    &bw,
                    portMAX_DELAY
                );
                if (w_err != ESP_OK) break;
                if (bw == 0) {
                    delay(1);
                    continue;
                }
                written_offset += bw;
            }
            streamWatchdog = millis() + 6000;
        }
    }

    client.stop();
    i2s_zero_dma_buffer(I2S_SPK_PORT);
    isPlaying = false;
    Serial.printf("%s (%u / %u PCM bytes). Press BOOT or send 'p' to replay.\n",
                  stoppedEarly ? "⏹️ Playback stopped" : "✓ Song finished",
                  total_pcm_received, wavDataSize);
}

void setup() {
    Serial.begin(115200);
    delay(800);
    pinMode(BUTTON_PIN, INPUT_PULLUP);
    setupI2SSpeaker();

    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.persistent(false);
    WiFi.setAutoReconnect(true);

    Serial.printf("\n[Wi-Fi] Connecting to '%s'...\n", WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    unsigned long start = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - start < 20000UL) {
        delay(500);
        Serial.print(".");
    }
    Serial.println();

    if (WiFi.status() == WL_CONNECTED) {
        Serial.print("[Wi-Fi] Connected! ESP32 IP: ");
        Serial.println(WiFi.localIP());
        playSongFromServer();
    } else {
        Serial.println("❌ Wi-Fi failed to connect. Will retry in loop().");
    }
}

void loop() {
    if (WiFi.status() != WL_CONNECTED) {
        static unsigned long lastRetry = 0;
        if (millis() - lastRetry > 10000UL) {
            lastRetry = millis();
            WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
        }
    }

    if (digitalRead(BUTTON_PIN) == LOW && !isPlaying) {
        delay(40);
        if (digitalRead(BUTTON_PIN) == LOW) {
            while (digitalRead(BUTTON_PIN) == LOW) delay(10);
            playSongFromServer();
        }
    }

    while (Serial.available() > 0) {
        char ch = (char)Serial.read();
        if ((ch == 'p' || ch == 'P') && !isPlaying) {
            playSongFromServer();
        }
    }

    delay(20);
}
