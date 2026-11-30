#pragma once

// Arduino surface for the LSM6DSO adapter suite. Print accepts only flash
// strings and numbers, so a RAM string literal in a print call does not compile.
#include <stddef.h>
#include <stdint.h>
#include <string>

class __FlashStringHelper;
#define F(literal) (reinterpret_cast<const __FlashStringHelper *>(literal))
#define DEC 10
#define HEX 16

class Print
{
public:
    std::string output;

    void print(const __FlashStringHelper *text)
    {
        output += reinterpret_cast<const char *>(text);
    }
    // Like the AVR core: no zero padding, uppercase hex.
    void print(uint8_t value, int base)
    {
        const char digits[] = "0123456789ABCDEF";
        std::string text;
        do
        {
            text.insert(text.begin(), digits[value % base]);
            value = static_cast<uint8_t>(value / base);
        } while (value != 0);
        output += text;
    }
    void println() { output += '\n'; }
};

extern Print Serial;

static constexpr uint8_t INPUT = 0, OUTPUT = 1, INPUT_PULLUP = 2;
static constexpr uint8_t LOW = 0, HIGH = 1;
static constexpr uint8_t SDA = 20, SCL = 21;

// Defined by the suite.
unsigned long millis();
void delay(unsigned long);
void delayMicroseconds(unsigned int);
void pinMode(uint8_t, uint8_t);
void digitalWrite(uint8_t, uint8_t);
int digitalRead(uint8_t);
