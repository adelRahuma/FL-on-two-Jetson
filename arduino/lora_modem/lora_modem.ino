/*
  lora_modem.ino - turns an Arduino Uno + Dragino LoRa Shield v1.4 into a USB <-> LoRa "modem".

  The computer (Jetson or PC) does all the real work: post-quantum handshake, encryption,
  compression, federated learning. This sketch only moves raw bytes between USB serial and the
  SX1276 radio, and reports signal quality and measured airtime.

  Needs the "LoRa" library by Sandeep Mistry (Arduino IDE: Tools > Manage Libraries > search "LoRa").

  Dragino LoRa Shield v1.4 pins on an Uno: NSS (chip select) = D10, RESET = D9, DIO0 = D2.

  ---------------------------------------------------------------------------------------------
  Serial protocol (115200 baud, binary). Every frame, in both directions:
      0xAA 0x55 | type (1 B) | length (2 B, big-endian) | payload (length B) | check (1 B)
  check = XOR of the type byte, both length bytes and every payload byte.

  Computer -> modem
    0x01 CFG   payload: freq Hz (4 B) | SF (1) | bandwidth Hz (4 B) | CR denominator 5-8 (1) |
                        TX power dBm (1, signed) | CRC on (1)                       = 12 B
    0x02 TX    payload: the LoRa packet to send (1-255 B)
    0x03 PING  payload: none

  Modem -> computer
    0x81 READY   payload: firmware version (1 B)          sent once after reset
    0x82 TXDONE  payload: airtime in microseconds (4 B)   measured around the transmission
    0x83 RX      payload: RSSI dBm (2 B, signed) | SNR x4 (1 B, signed) | packet bytes
    0x84 ERROR   payload: error code (1 B)
    0x85 CFGOK   payload: none
    0x86 PONG    payload: firmware version (1 B)

  The computer must wait for TXDONE (or ERROR) before sending the next command: during a
  transmission the Uno is busy and its 64-byte serial input buffer could overflow.
  ---------------------------------------------------------------------------------------------
*/
#include <SPI.h>
#include <LoRa.h>

const uint8_t FW_VERSION = 1;
const long BAUD = 115200;
const int PIN_NSS = 10, PIN_RST = 9, PIN_DIO0 = 2;   // Dragino LoRa Shield v1.4

enum : uint8_t {
  T_CFG = 0x01, T_TX = 0x02, T_PING = 0x03,
  R_READY = 0x81, R_TXDONE = 0x82, R_RX = 0x83, R_ERROR = 0x84, R_CFGOK = 0x85, R_PONG = 0x86
};
enum : uint8_t {
  E_RADIO_INIT = 1, E_BAD_CHECK = 2, E_BAD_LENGTH = 3, E_BAD_CFG = 4, E_UNKNOWN = 5, E_TX_FAILED = 6
};

const uint16_t MAX_PAYLOAD = 255 + 3;  // largest frame payload: RX header (3 B) + 255 B packet
uint8_t rxBuf[MAX_PAYLOAD];            // incoming serial frame payload
uint8_t pktBuf[255];                   // packet received from the radio

// ------------------------------------------------------------------ serial output
void sendFrame(uint8_t type, const uint8_t *hdr, uint16_t hdrLen, const uint8_t *data, uint16_t dataLen) {
  uint16_t len = hdrLen + dataLen;
  uint8_t lenHi = len >> 8, lenLo = len & 0xFF;
  uint8_t check = type ^ lenHi ^ lenLo;
  Serial.write(0xAA); Serial.write(0x55);
  Serial.write(type); Serial.write(lenHi); Serial.write(lenLo);
  for (uint16_t i = 0; i < hdrLen; i++) { Serial.write(hdr[i]); check ^= hdr[i]; }
  for (uint16_t i = 0; i < dataLen; i++) { Serial.write(data[i]); check ^= data[i]; }
  Serial.write(check);
}

void sendSimple(uint8_t type, uint8_t value) { sendFrame(type, &value, 1, nullptr, 0); }
void sendError(uint8_t code) { sendSimple(R_ERROR, code); }

uint32_t be32(const uint8_t *p) {
  return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | p[3];
}

// ------------------------------------------------------------------ commands
void handleCfg(const uint8_t *p, uint16_t len) {
  if (len != 12) { sendError(E_BAD_LENGTH); return; }
  uint32_t freq = be32(p);
  uint8_t sf = p[4];
  uint32_t bw = be32(p + 5);
  uint8_t cr = p[9];
  int8_t power = (int8_t)p[10];
  uint8_t crc = p[11];
  if (sf < 6 || sf > 12 || cr < 5 || cr > 8 || power < 2 || power > 20) { sendError(E_BAD_CFG); return; }
  LoRa.idle();
  LoRa.setFrequency(freq);
  LoRa.setSpreadingFactor(sf);      // the library also sets low-data-rate optimisation for SF11/12
  LoRa.setSignalBandwidth(bw);
  LoRa.setCodingRate4(cr);
  LoRa.setTxPower(power);           // PA_BOOST output, as used on the Dragino shield
  if (crc) LoRa.enableCrc(); else LoRa.disableCrc();
  sendFrame(R_CFGOK, nullptr, 0, nullptr, 0);
}

void handleTx(const uint8_t *p, uint16_t len) {
  if (len < 1 || len > 255) { sendError(E_BAD_LENGTH); return; }
  if (!LoRa.beginPacket()) { sendError(E_TX_FAILED); return; }
  LoRa.write(p, len);                     // fills the radio's FIFO (fast, over SPI)
  uint32_t t0 = micros();
  LoRa.endPacket();                       // blocks until the radio reports "transmission done"
  uint32_t airtime = micros() - t0;
  uint8_t out[4] = { (uint8_t)(airtime >> 24), (uint8_t)(airtime >> 16), (uint8_t)(airtime >> 8), (uint8_t)airtime };
  sendFrame(R_TXDONE, out, 4, nullptr, 0);
}

void handleFrame(uint8_t type, const uint8_t *p, uint16_t len) {
  switch (type) {
    case T_CFG:  handleCfg(p, len); break;
    case T_TX:   handleTx(p, len); break;
    case T_PING: sendSimple(R_PONG, FW_VERSION); break;
    default:     sendError(E_UNKNOWN);
  }
}

// ------------------------------------------------------------------ serial input parser
enum ParseState : uint8_t { WAIT_AA, WAIT_55, TYPE, LEN_HI, LEN_LO, PAYLOAD, CHECK };
ParseState state = WAIT_AA;
uint8_t fType, fCheck;
uint16_t fLen, fPos;

void parseByte(uint8_t b) {
  switch (state) {
    case WAIT_AA: if (b == 0xAA) state = WAIT_55; break;
    case WAIT_55: state = (b == 0x55) ? TYPE : (b == 0xAA ? WAIT_55 : WAIT_AA); break;
    case TYPE:    fType = b; fCheck = b; state = LEN_HI; break;
    case LEN_HI:  fLen = (uint16_t)b << 8; fCheck ^= b; state = LEN_LO; break;
    case LEN_LO:
      fLen |= b; fCheck ^= b; fPos = 0;
      if (fLen > MAX_PAYLOAD) { sendError(E_BAD_LENGTH); state = WAIT_AA; }
      else state = (fLen == 0) ? CHECK : PAYLOAD;
      break;
    case PAYLOAD:
      rxBuf[fPos++] = b; fCheck ^= b;
      if (fPos == fLen) state = CHECK;
      break;
    case CHECK:
      if (b == fCheck) handleFrame(fType, rxBuf, fLen); else sendError(E_BAD_CHECK);
      state = WAIT_AA;
      break;
  }
}

// ------------------------------------------------------------------ setup and main loop
void setup() {
  Serial.begin(BAUD);
  while (!Serial) {}
  LoRa.setPins(PIN_NSS, PIN_RST, PIN_DIO0);
  if (!LoRa.begin(868100000L)) {           // default: 868.1 MHz; the computer reconfigures with CFG
    while (true) { sendError(E_RADIO_INIT); delay(1000); }
  }
  LoRa.setSpreadingFactor(7);
  LoRa.setSignalBandwidth(125000);
  LoRa.setCodingRate4(5);
  LoRa.setTxPower(14);
  LoRa.enableCrc();
  sendSimple(R_READY, FW_VERSION);
}

void loop() {
  while (Serial.available()) parseByte((uint8_t)Serial.read());

  int n = LoRa.parsePacket();              // also (re)arms the receiver
  if (n > 0) {
    uint16_t len = 0;
    while (LoRa.available() && len < sizeof(pktBuf)) pktBuf[len++] = (uint8_t)LoRa.read();
    int16_t rssi = (int16_t)LoRa.packetRssi();
    int8_t snr4 = (int8_t)(LoRa.packetSnr() * 4.0f);
    uint8_t hdr[3] = { (uint8_t)(rssi >> 8), (uint8_t)rssi, (uint8_t)snr4 };
    sendFrame(R_RX, hdr, 3, pktBuf, len);
  }
}
