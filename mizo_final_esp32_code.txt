/*

 * =================================================================================

 * MIZO 3.0 — ESP32-S3 ROBOTIC TUTOR FIRMWARE

 * Mode: MICROPHONE TRANSCRIPTION & SPEAKER TEST MODE

 * Microcontroller: ESP32-S3 (WROOM-1 / N8R2 / N16R8)

 * Audio In:  INMP441 I2S MEMS Microphone (32-bit slot -> 16-bit 16kHz PCM WAV)

 * Audio Out: MAX98357A I2S Class-D DAC Amplifier + Speaker (16-bit 16kHz PCM)

 * =================================================================================

 *

 * HARDWARE WIRING (Verified Physical Hardware):

 * ---------------------------------------------------------------------------------

 * INMP441 (Microphone) -> ESP32-S3:

 *   VDD  --> 3.3V

 *   GND  --> GND

 *   L/R  --> GND (Left Channel)

 *   SCK  --> GPIO 4  (Serial Clock / BCLK)

 *   WS   --> GPIO 5  (Word Select / LRCLK)

 *   SD   --> GPIO 6  (Serial Data Output / DOUT)

 *

 * MAX98357A (Speaker DAC) -> ESP32-S3:
 *   VIN  --> 5V (USE 5V for max 3W loudness; add 470-1000uF + 0.1uF cap across VIN-GND)
 *   GND  --> GND (Keep short star ground shared with ESP32-S3)
 *   BCLK --> GPIO 18 (Bit Clock)
 *   LRC  --> GPIO 21 (Left/Right Clock / WS)
 *   DIN  --> GPIO 17 (Data In; moved off GPIO 20/USB_D+ for noise-free audio)
 *   GAIN --> GND via 100k resistor for MAX 15dB (or direct GND for 12dB; floating = 9dB)

 *

 * TEST TRIGGER (Hardware Button):

 *   BOOT Button --> GPIO 0 (Press to trigger 5-second record & transcribe test)

 * =================================================================================

 */



#include <WiFi.h>
#include <HTTPClient.h>
#include <driver/i2s_std.h>
#include <driver/gpio.h>
#include <math.h>



// ---------------------------------------------------------------------------------

// LOCAL CREDENTIALS & SECRETS CONFIGURATION

// ---------------------------------------------------------------------------------

// Reuses credentials from secrets.h in this same directory.

// secrets.h is excluded from Git via .gitignore to keep credentials private.

#if __has_include("secrets.h")

  #include "secrets.h"

  const char* WIFI_SSID     = SECRET_WIFI_SSID;

  const char* WIFI_PASSWORD = SECRET_WIFI_PASSWORD;

#else

  const char* WIFI_SSID     = "MizoTest";

  const char* WIFI_PASSWORD = "";

#endif



// Mizo Cloud Server Configuration
#ifdef SECRET_SERVER_IP
  const char* MIZO_SERVER_IP   = SECRET_SERVER_IP;
#else
  const char* MIZO_SERVER_IP   = "10.60.84.52";
#endif

#ifdef SECRET_SERVER_PORT
  const int   MIZO_SERVER_PORT = SECRET_SERVER_PORT;
#else
  const int   MIZO_SERVER_PORT = 8000;
#endif



// Device API key (Configured in Mizo Admin or secrets.h)
#ifdef SECRET_DEVICE_API_KEY
  const char* DEVICE_API_KEY = SECRET_DEVICE_API_KEY;
#else
  const char* DEVICE_API_KEY = "CHANGE_ME_DEVICE_API_KEY";
#endif



// ---------------------------------------------------------------------------------

// AUDIO CONFIGURATION

// ---------------------------------------------------------------------------------

#define SAMPLE_RATE         16000

#define RECORD_SECONDS      5      // 5-second test capture

#define TOTAL_SAMPLES       (SAMPLE_RATE * RECORD_SECONDS)

#define BUFFER_SIZE_BYTES   (TOTAL_SAMPLES * sizeof(int16_t)) // 16-bit Mono (160,000 bytes)



// I2S Microphone Pins (INMP441)

#define I2S_MIC_PORT        I2S_NUM_0

#define I2S_MIC_SCK         4   // SCK (Serial Clock / BCLK)

#define I2S_MIC_WS          5   // WS  (Word Select / LRCLK)

#define I2S_MIC_SD          6   // SD  (Serial Data from Mic)



// I2S Speaker Pins (MAX98357A)

#define I2S_SPK_PORT        I2S_NUM_1

#define I2S_SPK_BCLK        18  // BCLK (Bit Clock)

#define I2S_SPK_LRC         21  // LRC  (Word Select / LRCLK)

#define I2S_SPK_DIN         17  // DIN  (Data In to DAC; GPIO 17 avoids USB_D+ on GPIO 20)



// BOOT button on ESP32-S3 DevKit

#define BUTTON_PIN          0



// Voice Activity Detection (VAD) parameters for standby mode

#define VAD_CHUNK_SAMPLES          256

#define SPEECH_THRESHOLD           1550

#define REQUIRED_CONSECUTIVE_HITS  4

#define WAKE_SPEECH_THRESHOLD      2100
#define WAKE_REQUIRED_HITS         4
#define WAKE_RECORD_SAMPLES        (SAMPLE_RATE * 5 / 2) // 2.5s max wake-phrase capture

#define VAD_COOLDOWN_MS            1200
#define MIN_SPEECH_RECORD_MS       600    // Minimum recording length before silence cutoff can trigger
#define END_SILENCE_CUTOFF_MS      650    // Stop recording ~650ms after speaker finishes talking
#define PLAYBACK_GAIN              1.00f  // Unity gain: server outputs -10 dBFS compressed speech @ -1.1 dBFS peak ceiling (use GAIN pin for hardware 12-15dB boost)



// Recording buffer in PSRAM or Heap

uint8_t* record_buffer = NULL;

unsigned long vad_cooldown_until = 0;

int consecutive_speech_hits = 0;

bool is_test_running = false;
bool is_snoozed = false;
bool stop_requested = false;
bool trigger_listen_now = false;
long last_known_stop_seq = -1;
long last_known_wake_seq = -1;
long last_known_listen_seq = -1;

uint32_t currentSpkSampleRate = SAMPLE_RATE;
i2s_chan_handle_t mic_rx_chan = NULL;
i2s_chan_handle_t spk_tx_chan = NULL;



// ---------------------------------------------------------------------------------

// 32-BIT TO 16-BIT SAMPLE CONVERSION

// ---------------------------------------------------------------------------------

// The INMP441 MEMS microphone transmits 24-bit audio inside a 32-bit I2S slot.

// Shifting right by 14 provides clean standard gain (+12 dB over 16-bit truncation)

// while strict saturation clamping [-32768, 32767] prevents integer overflow.

inline int16_t clampInt16(int32_t val) {
    if (val > 32767)  return 32767;
    if (val < -32768) return -32768;
    return (int16_t)val;
}

// First-order IIR high-pass / DC-blocker to eliminate MEMS DC offset and small-speaker rattle
struct AudioHighPassFilter {
    float alpha = 0.967f;
    float prevIn = 0.0f;
    float prevOut = 0.0f;

    void configure(float cutoffHz, uint32_t sampleRate) {
        if (sampleRate < 8000) sampleRate = 16000;
        float dt = 1.0f / (float)sampleRate;
        float rc = 1.0f / (2.0f * 3.14159265f * cutoffHz);
        alpha = rc / (rc + dt);
        prevIn = 0.0f;
        prevOut = 0.0f;
    }

    inline float process(float x) {
        float y = alpha * (prevOut + x - prevIn);
        prevIn = x;
        prevOut = y;
        return y;
    }
};

AudioHighPassFilter micHpf;
bool micHpfInitialized = false;

inline int16_t convertSlot32ToPcm16(int32_t slot) {
    if (!micHpfInitialized) {
        micHpf.configure(85.0f, SAMPLE_RATE); // Strip INMP441 DC bias + breath rumble (<85Hz)
        micHpfInitialized = true;
    }
    int32_t raw = slot >> 14;
    int32_t filtered = (int32_t)lroundf(micHpf.process((float)raw));
    return clampInt16(filtered);
}

// Configurable playback gain with smooth soft-knee saturation protection (prevents flat-top distortion)
inline int16_t applyGainAndClamp(int16_t sample, float gain) {
    if (gain == 1.0f) return sample;
    int32_t amplified = (int32_t)(sample * gain);
    // Smooth asymptotic saturation above 28,000 to eliminate flat-top clipping distortion
    if (amplified > 28000) {
        int32_t excess = amplified - 28000;
        amplified = 28000 + (excess * 4767) / (excess + 4767);
    } else if (amplified < -28000) {
        int32_t excess = -amplified - 28000;
        amplified = -(28000 + (excess * 4768) / (excess + 4768));
    }
    return clampInt16(amplified);
}

// On-device clarity conditioning for MAX98357A small speaker:
// 1. 150Hz DC/sub-bass rattle removal
// 2. Mild vocal presence boost (+1.5dB upper-mid crispness without harshness)
// 3. Quiet pause floor gate + 10ms anti-pop start fade-in
struct SpeakerClarityDSP {
    AudioHighPassFilter spkHpfL;
    AudioHighPassFilter spkHpfR;
    float prevSampleL = 0.0f;
    float prevSampleR = 0.0f;
    uint32_t fadeSamples = 160;
    uint32_t processedFrames = 0;

    void reset(uint32_t sampleRate) {
        spkHpfL.configure(150.0f, sampleRate);
        spkHpfR.configure(150.0f, sampleRate);
        prevSampleL = 0.0f;
        prevSampleR = 0.0f;
        fadeSamples = max((uint32_t)64, sampleRate / 100); // 10ms smooth fade-in
        processedFrames = 0;
    }

    inline int16_t processChannel(int16_t input, AudioHighPassFilter& hpf, float& prevS, bool applyFade, uint32_t frameIdx) {
        float x = hpf.process((float)input);
        // Subtle high-frequency articulation lift (+15% first-difference blend) for clear consonants
        float diff = x - prevS;
        prevS = x;
        float crisp = x + 0.15f * diff;

        // Clean pause gate: silence tiny DAC floor jitter during quiet gaps
        if (fabsf(crisp) < 10.0f) {
            crisp = 0.0f;
        }
        if (applyFade && frameIdx < fadeSamples) {
            crisp *= (float)frameIdx / (float)fadeSamples;
        }
        int16_t conditioned = clampInt16((int32_t)lroundf(crisp));
        return applyGainAndClamp(conditioned, PLAYBACK_GAIN);
    }
};



// ---------------------------------------------------------------------------------

// I2S DRIVER INITIALIZATION (Native ESP-IDF 5.x Standard Mode for ESP32-S3 Core 3.x)

// ---------------------------------------------------------------------------------

void setupI2SMicrophone() {
    gpio_reset_pin((gpio_num_t)I2S_MIC_SCK);
    gpio_reset_pin((gpio_num_t)I2S_MIC_WS);
    gpio_reset_pin((gpio_num_t)I2S_MIC_SD);

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_MIC_PORT, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 6;
    chan_cfg.dma_frame_num = 256;
    chan_cfg.auto_clear = false;
    i2s_new_channel(&chan_cfg, NULL, &mic_rx_chan);

    i2s_std_config_t std_cfg = {
        I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        {
            I2S_GPIO_UNUSED,
            (gpio_num_t)I2S_MIC_SCK,
            (gpio_num_t)I2S_MIC_WS,
            I2S_GPIO_UNUSED,
            (gpio_num_t)I2S_MIC_SD,
            {0, 0, 0}
        }
    };
    std_cfg.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT; // INMP441 L/R tied to GND (Left channel)

    i2s_channel_init_std_mode(mic_rx_chan, &std_cfg);
    i2s_channel_enable(mic_rx_chan);
}

void setupI2SSpeaker() {
    gpio_reset_pin((gpio_num_t)I2S_SPK_BCLK);
    gpio_reset_pin((gpio_num_t)I2S_SPK_LRC);
    gpio_reset_pin((gpio_num_t)I2S_SPK_DIN);
    gpio_set_pull_mode((gpio_num_t)I2S_SPK_DIN, GPIO_FLOATING);

    i2s_chan_config_t chan_cfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_SPK_PORT, I2S_ROLE_MASTER);
    chan_cfg.dma_desc_num = 8;
    chan_cfg.dma_frame_num = 512; // 8 x 512 stereo frames = 16KB (~256ms cushion)
    chan_cfg.auto_clear = true;
    i2s_new_channel(&chan_cfg, &spk_tx_chan, NULL);

    i2s_std_config_t std_cfg = {
        I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO),
        {
            I2S_GPIO_UNUSED,
            (gpio_num_t)I2S_SPK_BCLK,
            (gpio_num_t)I2S_SPK_LRC,
            (gpio_num_t)I2S_SPK_DIN,
            I2S_GPIO_UNUSED,
            {0, 0, 0}
        }
    };

    // Init in READY (disabled) state so BCLK/LRC stay off when idle (MAX98357A auto-mutes)
    i2s_channel_init_std_mode(spk_tx_chan, &std_cfg);
}

// Starts MAX98357A cleanly: pauses mic RX, sets sample rate while disabled, preloads zeros, then enables TX
void beginSpeakerOutput(uint32_t sampleRate = SAMPLE_RATE) {
    if (mic_rx_chan) {
        i2s_channel_disable(mic_rx_chan);
    }
    if (!spk_tx_chan) return;

    if (sampleRate >= 8000 && sampleRate <= 48000 && sampleRate != currentSpkSampleRate) {
        i2s_std_clk_config_t clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(sampleRate);
        i2s_channel_reconfig_std_clock(spk_tx_chan, &clk_cfg);
        currentSpkSampleRate = sampleRate;
    }

    // Preload clean silence into DMA BEFORE enabling TX so zero garbage shifts out on wakeup
    static const int16_t silenceWarmup[512] = {0}; // 256 stereo pairs (16ms @ 16kHz)
    size_t preloaded = 0;
    i2s_channel_preload_data(spk_tx_chan, silenceWarmup, sizeof(silenceWarmup), &preloaded);
    i2s_channel_enable(spk_tx_chan);

    // Give MAX98357A ~24-32ms clickless turn-on ramp with clean zeros before voice audio begins
    static const int16_t rampSilence[1024] = {0}; // 512 stereo pairs (32ms @ 16kHz)
    size_t bw = 0;
    i2s_channel_write(spk_tx_chan, rampSilence, sizeof(rampSilence), &bw, 200);
}

// Flushes trailing zeros, drains DMA, and disables TX clocks so MAX98357A returns to silent auto-shutdown
void endSpeakerOutput() {
    resetPlaybackStopMonitor();
    if (spk_tx_chan) {
        static const int16_t silenceTail[1024] = {0}; // 512 stereo pairs (32ms @ 16kHz)
        size_t bw = 0;
        i2s_channel_write(spk_tx_chan, silenceTail, sizeof(silenceTail), &bw, 200);
        delay(85);
        i2s_channel_disable(spk_tx_chan);
    }
    delay(10);
    if (mic_rx_chan) {
        micHpf.configure(85.0f, SAMPLE_RATE);
        micHpfInitialized = true;
        i2s_channel_enable(mic_rx_chan);
    }
}



// ---------------------------------------------------------------------------------

// WAV HEADER GENERATION (16kHz, 16-bit Mono RIFF WAV)

// ---------------------------------------------------------------------------------

void setupWavHeader(byte* header, int totalDataLen) {

    long totalAudioLen = totalDataLen;

    long totalDataLenPlusHeader = totalAudioLen + 36;

    long longSampleRate = SAMPLE_RATE;

    int channels = 1;

    long byteRate = SAMPLE_RATE * 2 * channels; // 16-bit = 2 bytes per sample



    header[0] = 'R'; header[1] = 'I'; header[2] = 'F'; header[3] = 'F';

    header[4] = (byte)(totalDataLenPlusHeader & 0xff);

    header[5] = (byte)((totalDataLenPlusHeader >> 8) & 0xff);

    header[6] = (byte)((totalDataLenPlusHeader >> 16) & 0xff);

    header[7] = (byte)((totalDataLenPlusHeader >> 24) & 0xff);

    header[8] = 'W'; header[9] = 'A'; header[10] = 'V'; header[11] = 'E';

    header[12] = 'f'; header[13] = 'm'; header[14] = 't'; header[15] = ' ';

    header[16] = 16; header[17] = 0; header[18] = 0; header[19] = 0; // 16 bytes for PCM

    header[20] = 1; header[21] = 0;                                  // AudioFormat 1 = PCM

    header[22] = (byte)channels; header[23] = 0;

    header[24] = (byte)(longSampleRate & 0xff);

    header[25] = (byte)((longSampleRate >> 8) & 0xff);

    header[26] = (byte)((longSampleRate >> 16) & 0xff);

    header[27] = (byte)((longSampleRate >> 24) & 0xff);

    header[28] = (byte)(byteRate & 0xff);

    header[29] = (byte)((byteRate >> 8) & 0xff);

    header[30] = (byte)((byteRate >> 16) & 0xff);

    header[31] = (byte)((byteRate >> 24) & 0xff);

    header[32] = (byte)(channels * 2); header[33] = 0;               // BlockAlign (2 bytes)

    header[34] = 16; header[35] = 0;                                 // BitsPerSample (16 bits)

    header[36] = 'd'; header[37] = 'a'; header[38] = 't'; header[39] = 'a';

    header[40] = (byte)(totalAudioLen & 0xff);

    header[41] = (byte)((totalAudioLen >> 8) & 0xff);

    header[42] = (byte)((totalAudioLen >> 16) & 0xff);

    header[43] = (byte)((totalAudioLen >> 24) & 0xff);

}



// ---------------------------------------------------------------------------------

// SPEAKER HARDWARE AUDIO SELF-TEST

// ---------------------------------------------------------------------------------

void testSpeaker() {
    Serial.println("\n🔊 [MAX98357A] Running speaker hardware audio self-test (440Hz tone @ amplitude 25000)...");
    beginSpeakerOutput(SAMPLE_RATE);
    const int freq = 440;
    const int num_samples = SAMPLE_RATE / 2; // 0.5s duration
    const int fade_samples = SAMPLE_RATE / 50; // 20ms anti-pop fade
    int16_t stereo_buffer[512]; // 256 stereo pairs
    size_t bytes_written = 0;

    int sample_idx = 0;
    while (sample_idx < num_samples) {
        int chunk_samples = min(256, num_samples - sample_idx);
        for (int i = 0; i < chunk_samples; i++) {
            int pos = sample_idx + i;
            float env = 1.0f;
            if (pos < fade_samples) env = (float)pos / fade_samples;
            else if (pos > num_samples - fade_samples) env = (float)(num_samples - pos) / fade_samples;
            float t = (float)pos / SAMPLE_RATE;
            int16_t val = (int16_t)(sin(2.0f * 3.14159265f * freq * t) * 25000.0f * env);
            stereo_buffer[2 * i]     = val; // Left
            stereo_buffer[2 * i + 1] = val; // Right
        }
        i2s_channel_write(spk_tx_chan, stereo_buffer, chunk_samples * 2 * sizeof(int16_t), &bytes_written, 1000);
        sample_idx += chunk_samples;
    }
    endSpeakerOutput();
    Serial.println("✓ [MAX98357A] Speaker hardware self-test complete (DAC muted cleanly).");
}



// ---------------------------------------------------------------------------------
// INMP441 RECORDING (UP TO 5 SECONDS, 16kHz, 16-BIT MONO, SMART SILENCE VAD CUTOFF)
// ---------------------------------------------------------------------------------
size_t recordSpeechAudio(int16_t* dest_buffer, size_t max_samples) {
    const size_t CHUNK_SLOTS = 256;
    int32_t slot_chunk[CHUNK_SLOTS];
    size_t samples_recorded = 0;
    size_t bytes_read = 0;

    int16_t min_sample = 32767;
    int16_t max_sample = -32768;
    int64_t sum_amp = 0;

    unsigned long start_time = millis();
    unsigned long speech_start_time = 0;
    unsigned long silence_start_time = 0;
    bool speech_detected = false;
    uint16_t active_speech_chunks = 0;
    int last_sec = -1;

    while (samples_recorded < max_samples) {
        int elapsed_sec = (millis() - start_time) / 1000;
        if (elapsed_sec != last_sec && elapsed_sec < RECORD_SECONDS) {
            last_sec = elapsed_sec;
            Serial.printf("  ... recording [%d/%d seconds max]\n", elapsed_sec + 1, RECORD_SECONDS);
        }

        size_t slots_to_read = min(CHUNK_SLOTS, max_samples - samples_recorded);
        esp_err_t err = i2s_channel_read(mic_rx_chan, slot_chunk, slots_to_read * sizeof(int32_t), &bytes_read, 1000);
        if (err != ESP_OK || bytes_read == 0) {
            delay(2);
            continue;
        }

        size_t slots_read = bytes_read / sizeof(int32_t);
        int32_t chunk_sum = 0;
        for (size_t i = 0; i < slots_read; i++) {
            int16_t pcm16 = convertSlot32ToPcm16(slot_chunk[i]);
            dest_buffer[samples_recorded++] = pcm16;

            if (pcm16 < min_sample) min_sample = pcm16;
            if (pcm16 > max_sample) max_sample = pcm16;
            int32_t abs_val = abs((int32_t)pcm16);
            sum_amp += abs_val;
            chunk_sum += abs_val;
        }

        int32_t chunk_avg = (slots_read > 0) ? (chunk_sum / (int32_t)slots_read) : 0;
        unsigned long now = millis();
        if (chunk_avg > 1200) {
            active_speech_chunks++;
        }
        if (chunk_avg > SPEECH_THRESHOLD) {
            speech_detected = true;
            if (speech_start_time == 0) speech_start_time = now;
            silence_start_time = 0;
        } else if (speech_detected) {
            if (silence_start_time == 0) {
                silence_start_time = now;
            } else if ((now - start_time) >= MIN_SPEECH_RECORD_MS &&
                       (now - silence_start_time) >= END_SILENCE_CUTOFF_MS) {
                Serial.printf("  [VAD] End of speech detected after %lu ms (silence: %lu ms)\n",
                              now - start_time, now - silence_start_time);
                break;
            }
        }
    }

    int32_t avg_amp = (samples_recorded > 0) ? (int32_t)(sum_amp / samples_recorded) : 0;
    int32_t peak_abs = max(abs((int32_t)min_sample), abs((int32_t)max_sample));
    Serial.printf("✓ Capture complete: %u samples (%u bytes PCM, %lu ms)\n",
                  samples_recorded, samples_recorded * sizeof(int16_t), millis() - start_time);
    Serial.printf("  [Mic Signal Level] Min: %d, Max: %d, Avg Amp: %d, SpeechChunks: %u\n",
                  min_sample, max_sample, avg_amp, active_speech_chunks);

    if (active_speech_chunks < 3 && avg_amp < 250 && peak_abs < 2200) {
        Serial.println("  ℹ️ [Noise Gate] No sustained speech energy detected — skipping upload (prevents phantom 'Thank you' hallucinations).");
        return 0;
    }
    return samples_recorded;
}



// ---------------------------------------------------------------------------------

// MICROPHONE TRANSCRIPTION & SPEAKER TEST RUNNER

// ---------------------------------------------------------------------------------

void runMicAndSpeakerTest(bool isWakeProbe = false) {
  

    if (is_test_running) return;

    is_test_running = true;
    stop_requested = false;



    Serial.println("\n=============================================================");
    Serial.println(isWakeProbe
        ? "👂 [WAKE LISTENING] Capturing potential 'Hey Mizo' wake phrase..."
        : "🎙️ [ACTIVE LISTENING] STARTING RECORDING & TRANSCRIPTION TURN");
    Serial.println("=============================================================");
    Serial.println("Speak clearly into the INMP441 microphone now...");

    if (!isWakeProbe) {
        reportHwPhase("listening");
    }

    // 1. Record speech from INMP441 (2.5s max for wake probe, 5s max for active turn)
    size_t maxCapSamples = isWakeProbe ? (size_t)WAKE_RECORD_SAMPLES : (size_t)TOTAL_SAMPLES;
    unsigned long t_cap_0 = millis();
    size_t recorded_samples = recordSpeechAudio((int16_t*)record_buffer, maxCapSamples);
    unsigned long capture_ms = millis() - t_cap_0;
    size_t total_pcm_bytes = recorded_samples * sizeof(int16_t);
    if (total_pcm_bytes == 0) {
        Serial.println("❌ No audio samples captured.");
        reportHwPhase(is_snoozed ? "snoozed" : "idle");
        is_test_running = false;
        return;
    }

    if (!isWakeProbe) {
        reportHwPhase("thinking");
    }

    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("❌ Wi-Fi disconnected! Cannot reach server.");
        is_test_running = false;
        return;
    }

    // 2. Connect to Mizo Server (TCP_NODELAY disables Nagle upload stalls)
    Serial.printf("\n📡 Connecting to Mizo Server at %s:%d...\n", MIZO_SERVER_IP, MIZO_SERVER_PORT);
    WiFiClient client;
    if (!client.connect(MIZO_SERVER_IP, MIZO_SERVER_PORT)) {
        Serial.printf("❌ Could not connect to Mizo Cloud Server at %s:%d\n", MIZO_SERVER_IP, MIZO_SERVER_PORT);
        is_test_running = false;
        return;
    }
    client.setNoDelay(true);
    client.setTimeout(15000);

    // 3. Prepare multipart form-data payload with 44-byte WAV header
    String boundary = "----MizoESP32Boundary" + String(millis());
    byte wavHeader[44];
    setupWavHeader(wavHeader, total_pcm_bytes);

    String head = "--" + boundary + "\r\n" +
                  "Content-Disposition: form-data; name=\"audio\"; filename=\"inmp441.wav\"\r\n" +
                  "Content-Type: audio/wav\r\n\r\n";
    String tail = "\r\n--" + boundary + "\r\n" +
                  "Content-Disposition: form-data; name=\"student_id\"\r\n\r\n1\r\n" +
                  "--" + boundary + "--\r\n";

    int totalPayloadLen = head.length() + 44 + total_pcm_bytes + tail.length();

    unsigned long t_up_0 = millis();
    Serial.printf("📡 Uploading %u bytes WAV stream to /api/v1/esp32/audio?format=audio...\n", total_pcm_bytes + 44);
    client.print("POST /api/v1/esp32/audio?format=audio HTTP/1.1\r\n");
    client.printf("Host: %s:%d\r\n", MIZO_SERVER_IP, MIZO_SERVER_PORT);
    client.printf("X-Device-Key: %s\r\n", DEVICE_API_KEY);
    client.printf("Content-Type: multipart/form-data; boundary=%s\r\n", boundary.c_str());
    client.printf("Content-Length: %d\r\n", totalPayloadLen);
    client.print("Connection: close\r\n\r\n");

    client.print(head);
    client.write(wavHeader, 44);

    // Stream 16-bit PCM in 4KB chunks for higher Wi-Fi throughput
    size_t offset = 0;
    while (offset < total_pcm_bytes) {
        size_t chunk = min((size_t)4096, total_pcm_bytes - offset);
        client.write(record_buffer + offset, chunk);
        offset += chunk;
    }

    client.print(tail);
    client.flush();
    unsigned long upload_ms = millis() - t_up_0;
    unsigned long t_wait_0 = millis();
    Serial.printf("✓ Audio uploaded in %lu ms! Waiting for Mizo server response...\n", upload_ms);

    // 4. Wait for HTTP response headers (30s timeout for Whisper STT & LLM)
    unsigned long timeout = millis() + 30000;
    while (client.connected() && !client.available()) {
        if (millis() > timeout) {
            Serial.println("❌ Timeout waiting for server response (30s limit reached).");
            client.stop();
            is_test_running = false;
            return;
        }
        delay(5);
    }
    unsigned long ttfb_ms = millis() - t_wait_0;

    auto readHttpLine = [&](String& outLine, unsigned long lineTimeoutMs) -> bool {
        outLine = "";
        unsigned long dl = millis() + lineTimeoutMs;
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
    };

    // 5. Read and print HTTP status line
    String statusLine = "";
    readHttpLine(statusLine, 5000);
    statusLine.trim();
    Serial.printf("\n-------------------------------------------------------------\n");
    Serial.printf("📥 [HTTP STATUS] %s (Server TTFB: %lu ms)\n", statusLine.c_str(), ttfb_ms);

    int statusCode = 0;
    int firstSpace = statusLine.indexOf(' ');
    if (firstSpace > 0) {
        statusCode = statusLine.substring(firstSpace + 1, firstSpace + 4).toInt();
    }

    // 6. Parse and print HTTP response headers
    String contentType = "";
    long contentLength = -1;
    String respLatencyHeader = "";
    String respVoiceState = "";
    String respWakeDetected = "";
    while (client.connected() || client.available()) {
        String line = "";
        if (!readHttpLine(line, 5000)) break;
        line.trim();
        if (line.length() == 0) break; // End of HTTP headers

        int colon = line.indexOf(':');
        if (colon > 0) {
            String headerName = line.substring(0, colon);
            String headerVal  = line.substring(colon + 1);
            headerName.trim();
            headerVal.trim();
            headerName.toLowerCase();
            if (headerName == "content-type") {
                contentType = headerVal;
                contentType.toLowerCase();
            } else if (headerName == "content-length") {
                contentLength = headerVal.toInt();
            } else if (headerName == "x-response-time-ms") {
                respLatencyHeader = headerVal;
            } else if (headerName == "x-voice-state") {
                respVoiceState = headerVal;
                respVoiceState.toUpperCase();
            } else if (headerName == "x-wake-detected") {
                respWakeDetected = headerVal;
                respWakeDetected.toLowerCase();
            }
        }
    }
    Serial.printf("⏱️ [LATENCY] Capture=%lu ms | Upload=%lu ms | ServerWait=%lu ms (Backend=%s ms)\n",
                  capture_ms, upload_ms, ttfb_ms, respLatencyHeader.length() ? respLatencyHeader.c_str() : "n/a");



    Serial.printf("📄 [CONTENT TYPE] %s\n", contentType.c_str());

    Serial.printf("📦 [CONTENT LENGTH] %ld bytes\n", contentLength);



    // 7. Check for HTTP errors

    if (statusCode != 200) {

        Serial.printf("❌ Server returned non-200 HTTP code: %d\n", statusCode);

        String errBody = client.readString();

        Serial.println("Error Body:");

        Serial.println(errBody);

        client.stop();

        is_test_running = false;

        return;

    }



    // 8. Handle JSON response (e.g. ignored in standby, control command, or metadata)

    if (contentType.indexOf("application/json") >= 0 || contentType.indexOf("audio") < 0) {

        Serial.println("ℹ️ [RESPONSE FORMAT] Server returned JSON data (No audio response to play).");

        String jsonBody = client.readString();

        Serial.println("\n--- RAW JSON BODY ---");

        Serial.println(jsonBody);

        Serial.println("---------------------");



        // Parse and print transcription text if present

        int tIdx = jsonBody.indexOf("\"transcript\":");

        if (tIdx >= 0) {

            int startQuote = jsonBody.indexOf('"', tIdx + 13);

            if (startQuote >= 0) {

                int endQuote = jsonBody.indexOf('"', startQuote + 1);

                if (endQuote >= 0) {

                    String transcript = jsonBody.substring(startQuote + 1, endQuote);

                    Serial.printf("\n📝 [TRANSCRIPTION] \"%s\"\n", transcript.c_str());

                }

            }

        }



        // Parse and print reply text if present

        int rIdx = jsonBody.indexOf("\"reply_text\":");

        if (rIdx >= 0) {

            int startQuote = jsonBody.indexOf('"', rIdx + 13);

            if (startQuote >= 0) {

                int endQuote = jsonBody.indexOf('"', startQuote + 1);

                if (endQuote >= 0) {

                    String reply = jsonBody.substring(startQuote + 1, endQuote);

                    Serial.printf("🤖 [MIZO REPLY]    \"%s\"\n", reply.c_str());

                }

            }

        }



        // Parse stop control command from JSON response ("Mizo stop" / dashboard stop)
        bool isStopResp = (jsonBody.indexOf("\"command\":\"stop\"") >= 0 ||
                           jsonBody.indexOf("\"command\": \"stop\"") >= 0 ||
                           jsonBody.indexOf("\"is_control_command\":true") >= 0 ||
                           jsonBody.indexOf("\"is_control_command\": true") >= 0);
        if (isStopResp) {
            long srvStop = -1;
            int sIdx = jsonBody.indexOf("\"stop_seq\":");
            if (sIdx >= 0) {
                srvStop = jsonBody.substring(sIdx + 11).toInt();
                if (srvStop > last_known_stop_seq) last_known_stop_seq = srvStop;
            }
            is_snoozed = true;
            stop_requested = true;
            consecutive_speech_hits = 0;
            reportHwPhase("snoozed");
            Serial.println("\n💤 [MIZO STOPPED] 'Mizo stop' acknowledged — speaker muted, waiting quietly for 'Hey Mizo' or dashboard button.");
        } else if (jsonBody.indexOf("\"ignored\":true") >= 0 || jsonBody.indexOf("\"ignored\": true") >= 0) {
            if (!isWakeProbe) {
                reportHwPhase(is_snoozed ? "snoozed" : "idle");
            }
        }

        client.stop();

        Serial.println(is_snoozed
            ? "\n💤 Snoozed — Say 'Hey Mizo', press BOOT (GPIO 0), or click Mic on dashboard."
            : "\n✓ Turn finished.");

        vad_cooldown_until = millis() + (isWakeProbe ? 350 : 600);
        is_test_running = false;

        return;

    }



    // 9. Handle WAV Audio stream response
    Serial.println("\n🔊 [RESPONSE FORMAT] Valid audio/wav stream detected! Parsing RIFF/WAV chunks...");
    auto readExactStream = [&](uint8_t* dst, size_t len, unsigned long timeoutMs) -> size_t {
        size_t got = 0;
        unsigned long deadline = millis() + timeoutMs;
        while (got < len && (client.connected() || client.available()) && millis() < deadline) {
            int av = client.available();
            if (av > 0) {
                int chunk = min((int)av, (int)(len - got));
                int r = client.readBytes((char*)(dst + got), chunk);
                if (r > 0) {
                    got += (size_t)r;
                    deadline = millis() + timeoutMs;
                }
            } else {
                delay(2);
            }
        }
        return got;
    };

    uint8_t riffHdr[12];
    if (readExactStream(riffHdr, 12, 5000) < 12) {
        Serial.println("❌ Incomplete RIFF/WAV header received from server!");
        client.stop();
        is_test_running = false;
        return;
    }

    if (riffHdr[0] != 'R' || riffHdr[1] != 'I' || riffHdr[2] != 'F' || riffHdr[3] != 'F' ||
        riffHdr[8] != 'W' || riffHdr[9] != 'A' || riffHdr[10] != 'V' || riffHdr[11] != 'E') {
        Serial.println("❌ Invalid WAV header (Missing RIFF/WAVE magic bytes)! Aborting playback.");
        client.stop();
        is_test_running = false;
        return;
    }

    bool foundFmt = false;
    bool foundData = false;
    uint16_t audioFormat = 0;
    uint16_t numChannels = 0;
    uint32_t wavSampleRate = 0;
    uint16_t bitsPerSample = 0;
    uint32_t wavDataSize = 0;
    uint8_t chunkHdr[8];

    while (!foundData && readExactStream(chunkHdr, 8, 5000) == 8) {
        uint32_t chunkSize = (uint32_t)chunkHdr[4]
                           | ((uint32_t)chunkHdr[5] << 8)
                           | ((uint32_t)chunkHdr[6] << 16)
                           | ((uint32_t)chunkHdr[7] << 24);

        if (chunkHdr[0] == 'f' && chunkHdr[1] == 'm' && chunkHdr[2] == 't' && chunkHdr[3] == ' ') {
            if (chunkSize < 16 || chunkSize > 256) {
                Serial.printf("❌ Invalid fmt chunk size: %u\n", chunkSize);
                client.stop();
                is_test_running = false;
                return;
            }
            uint8_t fmtBuf[256];
            if (readExactStream(fmtBuf, chunkSize, 5000) < chunkSize) {
                Serial.println("❌ Incomplete fmt chunk!");
                client.stop();
                is_test_running = false;
                return;
            }
            audioFormat   = fmtBuf[0] | (fmtBuf[1] << 8);
            numChannels   = fmtBuf[2] | (fmtBuf[3] << 8);
            wavSampleRate = (uint32_t)fmtBuf[4] | ((uint32_t)fmtBuf[5] << 8) | ((uint32_t)fmtBuf[6] << 16) | ((uint32_t)fmtBuf[7] << 24);
            bitsPerSample = fmtBuf[14] | (fmtBuf[15] << 8);
            foundFmt = true;
            if (chunkSize % 2 != 0) {
                uint8_t pad = 0;
                readExactStream(&pad, 1, 1000);
            }
        } else if (chunkHdr[0] == 'd' && chunkHdr[1] == 'a' && chunkHdr[2] == 't' && chunkHdr[3] == 'a') {
            wavDataSize = chunkSize;
            foundData = true;
        } else {
            uint32_t toSkip = chunkSize + (chunkSize % 2);
            uint8_t discardBuf[64];
            while (toSkip > 0) {
                size_t step = min((size_t)toSkip, sizeof(discardBuf));
                if (readExactStream(discardBuf, step, 3000) < step) break;
                toSkip -= step;
            }
        }
    }

    if (!foundFmt || !foundData) {
        Serial.println("❌ Missing fmt or data subchunk in WAV response!");
        client.stop();
        is_test_running = false;
        return;
    }

    Serial.printf("✓ Valid WAV Header: Format=%u (PCM), Channels=%u, Rate=%u Hz, Bits=%u, DataBytes=%u\n",
                  audioFormat, numChannels, wavSampleRate, bitsPerSample, wavDataSize);

    if (audioFormat != 1 || bitsPerSample != 16 ||
        (numChannels != 1 && numChannels != 2) ||
        wavSampleRate < 8000 || wavSampleRate > 48000) {
        Serial.println("❌ Unsupported WAV format!");
        client.stop();
        is_test_running = false;
        return;
    }

    Serial.printf("Speaker sample rate: %u Hz (Gain: %.2fx)\n", wavSampleRate, PLAYBACK_GAIN);

    // If we were snoozed and server returned valid speech WAV (e.g. "Hey Mizo" detected), wake up!
    if (is_snoozed && (respWakeDetected == "true" || (respVoiceState.length() > 0 && respVoiceState != "STANDBY" && respVoiceState != "WAKE_LISTENING"))) {
        is_snoozed = false;
        stop_requested = false;
        Serial.println("\n🎙️ [MIZO AWAKE] Wake phrase 'Hey Mizo' confirmed by server!");
    }

    // Stream PCM payload cleanly to MAX98357A I2S DAC speaker
    Serial.println("🔊 Preparing enhanced clear audio playback for MAX98357A...");

    SpeakerClarityDSP clarityDsp;
    clarityDsp.reset(wavSampleRate);

    const int frameAlignBytes = (numChannels == 2) ? 4 : 2;
    alignas(4) static int16_t stereoBuffer[2048]; // Up to 1024 stereo pairs (4KB) per I2S write
    auto writeFramesToSpeaker = [&](const int16_t* pcmSamples, int totalSamples) -> size_t {
        size_t bytesSent = 0;
        int totalFrames = (numChannels == 2) ? (totalSamples / 2) : totalSamples;
        int frameIdx = 0;
        while (frameIdx < totalFrames) {
            if (stop_requested || checkStopDuringPlayback()) {
                Serial.println("\n🛑 Playback interrupted immediately by Mizo Stop.");
                break;
            }
            int batch = min(1024, totalFrames - frameIdx);
            for (int i = 0; i < batch; i++) {
                uint32_t fIdx = clarityDsp.processedFrames++;
                int srcIdx = (numChannels == 2) ? ((frameIdx + i) * 2) : (frameIdx + i);
                int16_t cleanL = clarityDsp.processChannel(pcmSamples[srcIdx], clarityDsp.spkHpfL, clarityDsp.prevSampleL, true, fIdx);
                int16_t cleanR = (numChannels == 2)
                    ? clarityDsp.processChannel(pcmSamples[srcIdx + 1], clarityDsp.spkHpfR, clarityDsp.prevSampleR, true, fIdx)
                    : cleanL;
                stereoBuffer[2 * i]     = cleanL;
                stereoBuffer[2 * i + 1] = cleanR;
            }
            size_t outBytes = (size_t)batch * 2 * sizeof(int16_t);
            size_t writtenOffset = 0;
            const uint8_t* outPtr = (const uint8_t*)stereoBuffer;
            while (writtenOffset < outBytes) {
                size_t bw = 0;
                esp_err_t wErr = i2s_channel_write(spk_tx_chan, outPtr + writtenOffset, outBytes - writtenOffset, &bw, 2000);
                if (wErr != ESP_OK) { delay(1); break; }
                if (bw == 0) { delay(1); continue; }
                writtenOffset += bw;
                bytesSent += bw;
            }
            frameIdx += batch;
        }
        return bytesSent;
    };

    size_t total_pcm_received = 0;
    size_t total_played = 0;
    uint32_t underrun_count = 0;

    // Prefer jitter-free PSRAM full-reply buffering (up to 1.5MB ~48s @ 16kHz mono) to eliminate Wi-Fi audio glitches
    const uint32_t MAX_PSRAM_AUDIO_BYTES = 1572864UL;
    uint8_t* fullAudioBuf = NULL;
    if (wavDataSize > 0 && wavDataSize <= MAX_PSRAM_AUDIO_BYTES) {
        fullAudioBuf = (uint8_t*)ps_malloc(wavDataSize);
    }

    if (fullAudioBuf != NULL) {
        total_pcm_received = readExactStream(fullAudioBuf, wavDataSize, 8000);
        client.stop();

        pollServerControlState(true);
        size_t validBytes = total_pcm_received - (total_pcm_received % frameAlignBytes);
        if (validBytes > 0 && !stop_requested && !is_snoozed) {
            reportHwPhase("speaking");
            resetPlaybackStopMonitor();
            beginSpeakerOutput(wavSampleRate);
            total_played = writeFramesToSpeaker((const int16_t*)fullAudioBuf, (int)(validBytes / sizeof(int16_t)));
            endSpeakerOutput();
            reportHwPhase(is_snoozed ? "snoozed" : "idle");
        } else if (stop_requested || is_snoozed) {
            reportHwPhase("snoozed");
            Serial.println("🛑 Audio playback skipped due to Mizo Stop command.");
        }
        free(fullAudioBuf);
    } else {
        // Fallback streaming mode (with larger 16KB prebuffer cushion) if WAV size unknown or PSRAM unavailable
        size_t targetPrebuffer = 16384;
        if (wavDataSize > 0 && wavDataSize < targetPrebuffer) {
            targetPrebuffer = wavDataSize;
        }
        unsigned long prebufferTimeout = millis() + 1200;
        while (client.connected() && (size_t)client.available() < targetPrebuffer && millis() < prebufferTimeout) {
            delay(5);
        }

        pollServerControlState(true);
        if (stop_requested || is_snoozed) {
            client.stop();
            reportHwPhase("snoozed");
            Serial.println("🛑 Streaming playback skipped due to Mizo Stop command.");
        } else {
            reportHwPhase("speaking");
            resetPlaybackStopMonitor();
            beginSpeakerOutput(wavSampleRate);

        alignas(4) static uint8_t audioChunk[2048];
        uint8_t leftoverBytes[4] = {0, 0, 0, 0};
        int leftoverCount = 0;
        unsigned long lastDataAt = millis();
        unsigned long streamWatchdog = millis() + 30000;

        while (millis() < streamWatchdog) {
            if (wavDataSize > 0 && total_pcm_received >= wavDataSize) {
                break;
            }
            size_t avail = (size_t)client.available();
            if (avail == 0) {
                if (!client.connected()) {
                    break;
                }
                if ((millis() - lastDataAt) > 40 && total_pcm_received > 0) {
                    underrun_count++;
                }
                delay(2);
                continue;
            }

            int offset = leftoverCount;
            for (int i = 0; i < leftoverCount; i++) {
                audioChunk[i] = leftoverBytes[i];
            }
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
                if (readBytes > 0) {
                    total_pcm_received += (size_t)readBytes;
                    lastDataAt = millis();
                }
            }

            int totalBytes = offset + readBytes;
            int rem = totalBytes % frameAlignBytes;
            if (rem != 0) {
                for (int i = 0; i < rem; i++) {
                    leftoverBytes[i] = audioChunk[totalBytes - rem + i];
                }
                leftoverCount = rem;
                totalBytes -= rem;
            }

            if (totalBytes > 0) {
                total_played += writeFramesToSpeaker((const int16_t*)audioChunk, totalBytes / sizeof(int16_t));
                streamWatchdog = millis() + 6000;
            }
        }

        client.stop();
        endSpeakerOutput();
        reportHwPhase(is_snoozed ? "snoozed" : "idle");
        }
    }
    if (wavDataSize > 0 && total_pcm_received < wavDataSize) {
        Serial.printf("⚠️ Incomplete WAV payload: received %u / %u bytes (underrun checks: %u)\n",
                      total_pcm_received, wavDataSize, underrun_count);
    } else {
        Serial.printf("✓ Audio playback complete! Streamed %u PCM bytes (I2S TX: %u bytes, underruns: %u)\n",
                      total_pcm_received, total_played, underrun_count);
    }

    Serial.println("=============================================================");

    Serial.println(">>> Test finished. Press BOOT button (GPIO 0) to run again. <<<");

    Serial.println("=============================================================");



    vad_cooldown_until = millis() + VAD_COOLDOWN_MS;

    is_test_running = false;

}



// ---------------------------------------------------------------------------------

// CONTINUOUS MICROPHONE MONITORING (VAD on converted 16-bit PCM)

// ---------------------------------------------------------------------------------

bool detectSpeechActivity() {

    if (millis() < vad_cooldown_until || is_test_running) {

        return false;

    }



    int32_t slot_chunk[VAD_CHUNK_SAMPLES];

    size_t bytes_read = 0;

    esp_err_t err = i2s_channel_read(mic_rx_chan, slot_chunk, sizeof(slot_chunk), &bytes_read, 30);

    if (err != ESP_OK || bytes_read == 0) return false;



    size_t slots_read = bytes_read / sizeof(int32_t);
    if (slots_read == 0) return false;

    int32_t total_amplitude = 0;

    for (size_t i = 0; i < slots_read; i++) {

        int16_t pcm16 = convertSlot32ToPcm16(slot_chunk[i]);

        total_amplitude += abs((int32_t)pcm16);

    }

    int32_t avg_amplitude = total_amplitude / slots_read;



    int32_t threshold = is_snoozed ? WAKE_SPEECH_THRESHOLD : SPEECH_THRESHOLD;
    int reqHits = is_snoozed ? WAKE_REQUIRED_HITS : REQUIRED_CONSECUTIVE_HITS;

    if (avg_amplitude > threshold) {

        consecutive_speech_hits++;

        if (consecutive_speech_hits >= reqHits) {

            consecutive_speech_hits = 0;

            return true;

        }

    } else {

        consecutive_speech_hits = 0;

    }

    return false;

}



// ---------------------------------------------------------------------------------
// HEARTBEAT, REMOTE STOP/SNOOZE & WAKE CONTROL
// ---------------------------------------------------------------------------------

long extractJsonLong(const String& json, const char* key, long fallback) {
    String pattern = String("\"") + key + "\":";
    int idx = json.indexOf(pattern);
    if (idx < 0) return fallback;
    int pos = idx + pattern.length();
    while (pos < (int)json.length() && (json[pos] == ' ' || json[pos] == '\t')) pos++;
    if (pos >= (int)json.length()) return fallback;
    if (!isDigit(json[pos]) && json[pos] != '-') return fallback;
    return json.substring(pos).toInt();
}

void enterHardwareSnooze(const char* reason) {
    is_snoozed = true;
    stop_requested = true;
    consecutive_speech_hits = 0;
    Serial.printf("\n💤 [MIZO SNOOZED] Reason: %s\n", reason);
    Serial.println("   All continuous recording & speaker output stopped.");
    Serial.println("   Press BOOT (GPIO 0), send 'w'/'t' in Serial, or click Wake on dashboard to resume.\n");
}

void wakeFromHardwareSnooze(const char* reason) {
    is_snoozed = false;
    stop_requested = false;
    consecutive_speech_hits = 0;
    vad_cooldown_until = millis() + 400;
    Serial.printf("\n🎙️ [MIZO AWAKE] Reason: %s — listening resumed.\n", reason);
}

// Non-blocking playback stop monitor (polls /api/v1/esp32/ping cleanly without stalling I2S DMA)
WiFiClient pbStopClient;
bool pbStopReqActive = false;
unsigned long pbStopNextCheckAt = 0;
unsigned long pbStopStartedAt = 0;
String pbStopRespBuf = "";

void resetPlaybackStopMonitor() {
    if (pbStopClient.connected() || pbStopReqActive) {
        pbStopClient.stop();
    }
    pbStopReqActive = false;
    pbStopRespBuf = "";
    pbStopNextCheckAt = millis() + 250;
}

bool checkStopDuringPlayback() {
    if (stop_requested) return true;
    if (WiFi.status() != WL_CONNECTED) return false;

    unsigned long now = millis();
    if (!pbStopReqActive) {
        if (now < pbStopNextCheckAt) return false;
        pbStopNextCheckAt = now + 300;
        if (!pbStopClient.connect(MIZO_SERVER_IP, MIZO_SERVER_PORT, 40)) {
            return false;
        }
        pbStopClient.print("GET /api/v1/esp32/ping HTTP/1.1\r\n");
        pbStopClient.printf("Host: %s:%d\r\n", MIZO_SERVER_IP, MIZO_SERVER_PORT);
        pbStopClient.printf("X-Device-Key: %s\r\n", DEVICE_API_KEY);
        pbStopClient.print("Connection: close\r\n\r\n");
        pbStopReqActive = true;
        pbStopStartedAt = now;
        pbStopRespBuf = "";
        return false;
    }

    while (pbStopClient.available()) {
        char c = (char)pbStopClient.read();
        if (pbStopRespBuf.length() < 640) pbStopRespBuf += c;
    }

    if (!pbStopClient.connected() || (now - pbStopStartedAt) > 700) {
        pbStopClient.stop();
        pbStopReqActive = false;
        long srvStop = extractJsonLong(pbStopRespBuf, "stop_seq", -1);
        long srvWake = extractJsonLong(pbStopRespBuf, "wake_seq", -1);
        if (srvWake >= 0 && srvWake > last_known_wake_seq) {
            last_known_wake_seq = srvWake;
        }
        if (srvStop >= 0 && last_known_stop_seq >= 0 && srvStop > last_known_stop_seq) {
            last_known_stop_seq = srvStop;
            enterHardwareSnooze("Dashboard 'Mizo Stop' clicked during playback");
            return true;
        }
        pbStopRespBuf = "";
    }
    return false;
}

unsigned long lastWiFiRetry = 0;

void checkAndReconnectWiFi() {
    if (WiFi.status() == WL_CONNECTED) return;
    if (millis() - lastWiFiRetry < 10000UL) return;

    lastWiFiRetry = millis();
    Serial.printf("[Wi-Fi] Disconnected (status=%d). Retrying hotspot connection...\n",
                  (int)WiFi.status());
    WiFi.disconnect(false, false);
    delay(100);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
}

void reportHwPhase(const char* phase) {
    if (WiFi.status() != WL_CONNECTED) return;
    HTTPClient http;
    http.setConnectTimeout(400);
    http.setTimeout(400);
    String url = String("http://") + MIZO_SERVER_IP + ":" + String(MIZO_SERVER_PORT) + "/api/v1/esp32/ping?hw_phase=" + phase;
    http.begin(url);
    http.addHeader("X-Device-Key", DEVICE_API_KEY);
    http.GET();
    http.end();
}

unsigned long lastHeartbeat = 0;

void pollServerControlState(bool forceNow = false) {
    unsigned long interval = is_snoozed ? 1000UL : 800UL;
    if (!forceNow && (millis() - lastHeartbeat < interval)) {
        return;
    }
    lastHeartbeat = millis();

    if (WiFi.status() != WL_CONNECTED || (!forceNow && is_test_running)) {
        return;
    }

    HTTPClient http;
    http.setConnectTimeout(800);
    http.setTimeout(800);
    String url = String("http://") + MIZO_SERVER_IP + ":" + String(MIZO_SERVER_PORT) + "/api/v1/esp32/ping";
    http.begin(url);
    http.addHeader("X-Device-Key", DEVICE_API_KEY);
    int code = http.GET();
    if (code == 200) {
        String body = http.getString();
        long srvStop = extractJsonLong(body, "stop_seq", -1);
        long srvWake = extractJsonLong(body, "wake_seq", -1);
        long srvListen = extractJsonLong(body, "listen_seq", -1);

        if (last_known_stop_seq < 0 && srvStop >= 0) {
            last_known_stop_seq = srvStop;
        } else if (srvStop >= 0 && srvStop > last_known_stop_seq) {
            last_known_stop_seq = srvStop;
            if (!is_snoozed) {
                enterHardwareSnooze("Dashboard 'Mizo Stop' button pressed");
            }
        }

        if (last_known_wake_seq < 0 && srvWake >= 0) {
            last_known_wake_seq = srvWake;
        } else if (srvWake >= 0 && srvWake > last_known_wake_seq) {
            last_known_wake_seq = srvWake;
            if (is_snoozed) {
                wakeFromHardwareSnooze("Dashboard Wake / Manual Activation pressed");
            }
        }

        if (last_known_listen_seq < 0 && srvListen >= 0) {
            last_known_listen_seq = srvListen;
        } else if (srvListen >= 0 && srvListen > last_known_listen_seq) {
            last_known_listen_seq = srvListen;
            if (is_snoozed) {
                wakeFromHardwareSnooze("Dashboard Mic / 'Mizo' button pressed");
            }
            trigger_listen_now = true;
        }
    }
    http.end();
}



// ---------------------------------------------------------------------------------

// ARDUINO SETUP & LOOP

// ---------------------------------------------------------------------------------

void setup() {

    Serial.begin(115200);

    delay(1000);



    Serial.println("\n=============================================================");

    Serial.println("   MIZO 3.0 — MICROPHONE TRANSCRIPTION & SPEAKER TEST MODE   ");

    Serial.println("=============================================================");

    Serial.println("Hardware Setup:");

    Serial.println("  INMP441 Microphone : SCK=GPIO4, WS=GPIO5, SD=GPIO6, L/R=GND");

    Serial.println("  MAX98357A Speaker  : BCLK=GPIO18, LRC=GPIO21, DIN=GPIO17");

    Serial.println("  Test Trigger       : BOOT Button (GPIO 0)");

    Serial.printf("  Server Target      : http://%s:%d/api/v1/esp32/audio?format=audio\n", MIZO_SERVER_IP, MIZO_SERVER_PORT);

    Serial.println("=============================================================");

#if defined(ARDUINO_USB_CDC_ON_BOOT) && ARDUINO_USB_CDC_ON_BOOT
    if (I2S_SPK_DIN == 20) {
        Serial.println("⚠️ WARNING: USB CDC On Boot is ENABLED and shares GPIO 20 (USB_D+) with MAX98357A DIN!");
        Serial.println("   For clear speaker audio, use the UART USB port + disable USB CDC On Boot (or move DIN to GPIO 17).");
    }
#endif

    pinMode(BUTTON_PIN, INPUT_PULLUP);



    // Allocate 16-bit PCM recording buffer (160,000 bytes for 5 seconds @ 16kHz)

    record_buffer = (uint8_t*)ps_malloc(BUFFER_SIZE_BYTES);

    if (!record_buffer) {

        record_buffer = (uint8_t*)malloc(BUFFER_SIZE_BYTES);

    }

    if (!record_buffer) {

        Serial.println("❌ Failed to allocate recording buffer!");

        while (1) delay(1000);

    }

    Serial.printf("✓ Audio buffer allocated (%u bytes)\n", BUFFER_SIZE_BYTES);



    // Initialize I2S peripherals

    setupI2SMicrophone();

    setupI2SSpeaker();



    // Run working speaker test on startup

    testSpeaker();



    // Connect to Wi-Fi with a timeout and diagnostic output.
    // If the first attempt fails, loop() retries periodically.
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.persistent(false);
    WiFi.setAutoReconnect(true);

    Serial.printf("\n[Wi-Fi] Connecting to SSID '%s'...\n", WIFI_SSID);
    Serial.println("[Wi-Fi] Check that the phone hotspot uses 2.4 GHz.");
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

    const unsigned long wifiStart = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - wifiStart < 20000UL) {
        delay(500);
        Serial.printf("[Wi-Fi] status=%d, waiting...\n", (int)WiFi.status());
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.println("[Wi-Fi] Connected successfully.");
        Serial.print("[Wi-Fi] ESP32 IP: ");
        Serial.println(WiFi.localIP());
        Serial.print("[Wi-Fi] Gateway: ");
        Serial.println(WiFi.gatewayIP());
        Serial.print("[Wi-Fi] Signal strength (RSSI): ");
        Serial.print(WiFi.RSSI());
        Serial.println(" dBm");
        pollServerControlState(true);
    } else {
        Serial.println("[Wi-Fi] Connection timed out after 20 seconds.");
        Serial.println("[Wi-Fi] Verify SSID/password in secrets.h (if present).");
        Serial.println("[Wi-Fi] Try 2.4 GHz hotspot and WPA2-Personal security.");
        Serial.println("[Wi-Fi] Firmware will retry automatically in loop().");
    }



    Serial.println("\n=============================================================");

    Serial.println(">>> PRESS BOOT BUTTON (GPIO 0) TO RUN 5-SECOND TEST <<<");

    Serial.println("(Or send 't' in Serial Monitor to trigger test remotely)");

    Serial.println("Say: 'Hello Mizo' or any speech into the INMP441 microphone.");

    Serial.println("=============================================================\n");

}



void loop() {
    static bool previousButtonState = HIGH;
    static bool buttonArmed = true;

    // 0. Periodic control & heartbeat poll to server
    checkAndReconnectWiFi();

    pollServerControlState(false);

    if (trigger_listen_now) {
        trigger_listen_now = false;
        runMicAndSpeakerTest(false);
        return;
    }

    // 1. BOOT button: edge-triggered and non-blocking.
    // Do not wait forever for GPIO0 to be released.
    bool buttonState = digitalRead(BUTTON_PIN);
    if (buttonState == HIGH) {
        buttonArmed = true;
    }
    if (buttonArmed && previousButtonState == HIGH && buttonState == LOW) {
        delay(35); // debounce
        if (digitalRead(BUTTON_PIN) == LOW) {
            buttonArmed = false;
            if (is_snoozed) {
                wakeFromHardwareSnooze("BOOT button pressed");
            }
            Serial.println("\n[BUTTON] BOOT press confirmed; starting test.");
            runMicAndSpeakerTest(false);
            previousButtonState = digitalRead(BUTTON_PIN);
            return;
        }
    }
    previousButtonState = buttonState;

    // 2. Serial Monitor trigger: 't' test/wake, 'w' wake, 's' stop/snooze.
    while (Serial.available() > 0) {
        int incoming = Serial.read();
        if (incoming < 0) break;
        char ch = (char)incoming;
        Serial.printf("[DEBUG] Serial character received: %d\n", incoming);
        if (ch == 's' || ch == 'S') {
            enterHardwareSnooze("Serial 's' command");
            reportHwPhase("snoozed");
            return;
        }
        if (ch == 'w' || ch == 'W') {
            wakeFromHardwareSnooze("Serial 'w' command");
            reportHwPhase("idle");
            return;
        }
        if (ch == 't' || ch == 'T') {
            if (is_snoozed) {
                wakeFromHardwareSnooze("Serial 't' command");
            }
            Serial.println("[SERIAL] Test command received; starting recording.");
            runMicAndSpeakerTest(false);
            return;
        }
        // Ignore CR/LF characters sent by Serial Monitor.
    }

    // 3. Microphone VAD trigger (wake probe when snoozed for 'Hey Mizo', full capture when awake)
    if (detectSpeechActivity()) {
        if (is_snoozed) {
            Serial.println("\n[VOICE] Snooze wake probe triggered — checking for 'Hey Mizo'...");
            runMicAndSpeakerTest(true);
        } else {
            Serial.println("\n[VOICE] Continuous VAD: Speech activity detected by microphone!");
            runMicAndSpeakerTest(false);
        }
        return;
    }

    delay(20);
}
