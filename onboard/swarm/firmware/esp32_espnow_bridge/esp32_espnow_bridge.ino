/*
 * Прошивка прозрачного моста UART <-> ESP-NOW (Broadcast) для ESP32 / ESP32-C3 / ESP32-S3
 * Квадрокоптер «Сверх.Рой» («Обрик»), команда «Чемпионы» (Swarm_network_id = 44).
 *
 * Назначение:
 * - Каждая строка JSON (до '\n', <= 245 байт), полученная по UART (115200 8N1) от бортового
 *   компьютера дрона, мгновенно отправляется широковещательным кадром ESP-NOW (FF:FF:FF:FF:FF:FF).
 * - Каждый принятый из радиоэфира кадр ESP-NOW передаётся строкой с '\n' в UART бортового компьютера.
 *
 * Перед прошивкой уточните у организаторов номер радиоканала `ESPNOW_CHANNEL`!
 */

#include <WiFi.h>
#include <esp_now.h>
#include <esp_wifi.h>

static const uint8_t ESPNOW_CHANNEL = 1;           // Канал эфира организаторов (1..13)
static const uint32_t UART_BAUD = 115200;          // Стандарт Обрика: 115200 8N1
static const uint8_t BROADCAST_MAC[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

static char txBuf[250];
static size_t txLen = 0;
static bool discardLine = false;

// Совместимость сигнатуры callback между Arduino-ESP32 v2.x и v3.x
#if ESP_IDF_VERSION >= ESP_IDF_VERSION_VAL(5, 0, 0)
void onDataRecv(const esp_now_recv_info_t *info, const uint8_t *data, int len) {
#else
void onDataRecv(const uint8_t *mac, const uint8_t *data, int len) {
#endif
    if (len <= 0 || len > 249) {
        return;
    }
    Serial.write(data, len);
    if (data[len - 1] != '\n') {
        Serial.write('\n');
    }
}

void setup() {
    Serial.begin(UART_BAUD);
    WiFi.mode(WIFI_STA);
    WiFi.disconnect();

    esp_wifi_set_promiscuous(true);
    esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE);
    esp_wifi_set_promiscuous(false);

    if (esp_now_init() != ESP_OK) {
        Serial.println("#ERR ESP_NOW_INIT_FAILED");
        return;
    }

    esp_now_register_recv_cb(onDataRecv);

    esp_now_peer_info_t peerInfo = {};
    memcpy(peerInfo.peer_addr, BROADCAST_MAC, 6);
    peerInfo.channel = ESPNOW_CHANNEL;
    peerInfo.encrypt = false;
    esp_now_add_peer(&peerInfo);

    Serial.println("#READY ESP32_ESPNOW_BRIDGE CH=" + String(ESPNOW_CHANNEL));
}

void loop() {
    while (Serial.available() > 0) {
        char c = (char)Serial.read();
        if (c == '\r') {
            continue;
        }
        if (c == '\n') {
            if (!discardLine && txLen > 0) {
                esp_now_send(BROADCAST_MAC, (const uint8_t *)txBuf, txLen);
            }
            txLen = 0;
            discardLine = false;
        } else if (!discardLine && txLen < sizeof(txBuf) - 1) {
            txBuf[txLen++] = c;
        } else {
            discardLine = true;
        }
    }
}
