// SPDX-License-Identifier: Apache-2.0
// Minimal POSIX serial port (raw 8N1, read with timeout). Also works on a pseudo-terminal, which is how the
// tests connect the plugin to the rhw bus emulator (`rhw hw emulate-bus`).
#pragma once

#include <fcntl.h>
#include <poll.h>
#include <termios.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <stdexcept>
#include <string>

#include "rhw_feetech_hardware/protocol.hpp"

namespace rhw_feetech
{
class SerialPort
{
public:
  SerialPort() = default;
  SerialPort(const SerialPort &) = delete;
  SerialPort & operator=(const SerialPort &) = delete;
  ~SerialPort() { close(); }

  void open(const std::string & device, int baudrate)
  {
    close();
    fd_ = ::open(device.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
      throw std::runtime_error("cannot open " + device);
    }
    termios tio{};
    if (tcgetattr(fd_, &tio) != 0) {
      close();
      throw std::runtime_error("tcgetattr failed on " + device);
    }
    cfmakeraw(&tio);
    tio.c_cflag |= CLOCAL | CREAD;
    tio.c_cflag &= ~CSTOPB;
    speed_t sp = speed(baudrate);
    cfsetispeed(&tio, sp);
    cfsetospeed(&tio, sp);
    tio.c_cc[VMIN] = 0;
    tio.c_cc[VTIME] = 0;
    if (tcsetattr(fd_, TCSANOW, &tio) != 0) {
      close();
      throw std::runtime_error("tcsetattr failed on " + device);
    }
    tcflush(fd_, TCIOFLUSH);
  }

  void close()
  {
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  bool is_open() const { return fd_ >= 0; }

  void flush_input()
  {
    uint8_t buf[256];
    while (::read(fd_, buf, sizeof buf) > 0) {
    }
  }

  void write(const Bytes & data)
  {
    size_t done = 0;
    while (done < data.size()) {
      ssize_t n = ::write(fd_, data.data() + done, data.size() - done);
      if (n < 0) {
        if (errno == EAGAIN) {
          pollfd p{fd_, POLLOUT, 0};
          ::poll(&p, 1, 5);
          continue;
        }
        throw std::runtime_error("serial write failed");
      }
      done += static_cast<size_t>(n);
    }
  }

  // Read exactly n bytes or fewer if timeout_ms passes first.
  Bytes read(size_t n, int timeout_ms)
  {
    Bytes out;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (out.size() < n) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                          deadline - std::chrono::steady_clock::now())
                          .count();
      if (left <= 0) {
        break;
      }
      pollfd p{fd_, POLLIN, 0};
      if (::poll(&p, 1, static_cast<int>(left)) <= 0) {
        break;
      }
      uint8_t buf[64];
      ssize_t k = ::read(fd_, buf, std::min(sizeof buf, n - out.size()));
      if (k > 0) {
        out.insert(out.end(), buf, buf + k);
      }
    }
    return out;
  }

  // One request/reply: drop stale bytes, send, read the expected reply length.
  Bytes txrx(const Bytes & pkt, size_t expect, int timeout_ms)
  {
    flush_input();
    write(pkt);
    return expect ? read(expect, timeout_ms) : Bytes{};
  }

private:
  static speed_t speed(int baud)
  {
    switch (baud) {
      case 115200:
        return B115200;
      case 500000:
        return B500000;
      case 1000000:
        return B1000000;
      default:
        throw std::invalid_argument("unsupported baudrate " + std::to_string(baud));
    }
  }

  int fd_ = -1;
};

}  // namespace rhw_feetech
