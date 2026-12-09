# PotholEYE

**Dual-mode (manual & autonomous) smart rover for real-time pothole detection and road surface monitoring.**

---

## 📌 Overview
**PotholEYE** is a robotic vehicle designed to detect road potholes and surface defects in real time. It supports seamless switching between **Manual Mode** (remote-controlled driving) and **Autonomous Mode** (self-navigating with obstacle/pothole detection), making it ideal for road inspection, data logging, and smart-city applications.

---

## ✨ Features
- **Dual Operating Modes:**
  - **Manual Mode:** Control the rover remotely via Wi-Fi / Bluetooth / Web Dashboard.
  - **Autonomous Mode:** Self-driving navigation with automated pothole detection and avoidance/alerting.
- **Real-Time Pothole Detection:** Identifies potholes and uneven road surfaces using onboard sensors/computer vision.
- **Instant Alerts & Logging:** Flags detected potholes with timestamps/coordinates (optional GPS/buzzer/LED alerts).
- **Modular Codebase:** Cleanly separated firmware, detection logic, and hardware documentation.

---

## 📂 Repository Structure
```text
PotholEYE/
├── firmware/           # Microcontroller code (motor control, mode switching, sensors)
├── detection/          # Pothole detection scripts / ML model (if using camera/vision)
├── hardware/           # Circuit diagrams, pinout mappings, and Bill of Materials (BOM)
├── docs/               # Project photos, wiring guides, and demo videos
└── README.md           # Project documentation
```

---

## 🛠️ Hardware Components
*(Update this list to match your exact build)*
- **Microcontroller / SBC:** ESP32 / Arduino / Raspberry Pi
- **Motor Driver:** L298N / TB6612FNG
- **Chassis & Motors:** 2WD / 4WD Rover Chassis with DC Gear Motors
- **Detection Sensor:** Camera Module (ESP32-CAM / Pi Camera) and/or Ultrasonic / IR Sensors
- **Power Supply:** Li-ion Battery Pack (7.4V / 11.1V) + Buck Converter

---

## 🚀 Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com<your-username>/PotholEYE.git
cd PotholEYE
```

### 2. Hardware Setup
1. Refer to the wiring schematic inside the `hardware/` folder.
2. Connect the motors, motor driver, and detection sensors to your microcontroller.
3. Double-check power connections before powering on the battery pack.

### 3. Upload Firmware / Run Detection
- **Firmware:** Open the code inside `firmware/` using Arduino IDE / PlatformIO, select your board and port, and click **Upload**.
- **Vision / Detection (if applicable):**
  ```bash
  cd detection
  pip install -r requirements.txt
  python detect.py
  ```

---

## 🎮 Usage
1. Power on **PotholEYE**.
2. Connect to the rover's control interface (Bluetooth app / local web dashboard).
3. Select **Manual Mode** to steer the car manually, or switch to **Autonomous Mode** to let it scan and navigate automatically.
4. Monitor real-time pothole alerts on the dashboard or serial monitor.

---

## 🗺️ Roadmap
- [x] Basic chassis assembly and motor control
- [x] Manual & Autonomous mode switching
- [x] Pothole detection integration
- [ ] GPS geotagging for detected potholes
- [ ] Live map dashboard for road condition reporting

---

## 🤝 Contributing
Contributions, issues, and feature requests are welcome! Feel free to open an issue or submit a pull request.

---

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).
