
#include <Arduino.h>
#include <FS.h>
#include <LittleFS.h>
#include "driver/i2s.h"

#define BCLK_PIN 18
#define LRC_PIN  21
#define DIN_PIN  20

void setup() {
  Serial.begin(115200);

  if (!LittleFS.begin(true)) {
    Serial.println("LittleFS failed!");
    return;
  }

  i2s_config_t config = {};
  config.mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX);
  config.sample_rate = 22050;
  config.bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT;
  config.channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT;
  config.communication_format = I2S_COMM_FORMAT_STAND_I2S;
  config.dma_buf_count = 8;
  config.dma_buf_len = 256;
  config.use_apll = false;
  config.tx_desc_auto_clear = true;

  i2s_pin_config_t pins = {};
  pins.bck_io_num = BCLK_PIN;
  pins.ws_io_num = LRC_PIN;
  pins.data_out_num = DIN_PIN;
  pins.data_in_num = I2S_PIN_NO_CHANGE;

  i2s_driver_install(I2S_NUM_0, &config, 0, NULL);
  i2s_set_pin(I2S_NUM_0, &pins);

  File audio = LittleFS.open("/hello.wav", "r");

  if (!audio) {
    Serial.println("hello.wav not found!");
    return;
  }

  // Skip the standard 44-byte WAV header.
  audio.seek(44);

  uint8_t buffer[1024];

  while (audio.available()) {
    int bytesRead = audio.read(buffer, sizeof(buffer));

    size_t bytesWritten = 0;

    i2s_write(
      I2S_NUM_0,
      buffer,
      bytesRead,
      &bytesWritten,
      portMAX_DELAY
    );
  }

  audio.close();

  i2s_zero_dma_buffer(I2S_NUM_0);

  Serial.println("Speech completed!");
}

void loop() {
}
