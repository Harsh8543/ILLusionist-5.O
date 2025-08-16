-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
🎥 IllUSIONIST-5.0
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Illusionist 5.0 is a real-time computer vision project built with Python and OpenCV. It utilizes the system’s camera to provide interactive live video processing with keyboard-controlled functionalities such as dual/single window view and real-time visual effects.

🚀 Features
-----------------
📸 Camera Capture – Opens live video feed using OpenCV.
🖼 Single/Dual Window Mode – Switch between single and dual window visualization.
🎨 Live Effects (Illusions) – Add real-time filters and visual effects.
⌨️ Keyboard Shortcuts – Control the behavior directly from the terminal.
🛠 Customizable – Extend easily with new effects and controls.

📂 Project Structure
Illusionist-5.0/
│
├── Illusionist.py        # Main program file (run this one)
├── venv/                 # Virtual environment (auto-created by Python)
└── README.md             # Documentation
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
🛠 Installation
cd illusionist-5.0

(Optional but recommended) Create and activate a virtual environment

python -m venv venv
venv\Scripts\activate   # for Windows
source venv/bin/activate  # for Mac/Linux
---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

Install dependencies

pip install -r requirements.txt


or simply install OpenCV if not already:

pip install opencv-python
-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
▶️ Usage

Run the program:

python Illusionist.py

🎛 Controls (Keyboard Shortcuts)

q → Quit the application

s → Switch to single window mode

d → Switch to dual window mode

e → Apply illusion effect

ESC → Exit

📦 Dependencies

Python 3.8+

OpenCV

🤝 Contribution

Pull requests are welcome! If you’d like to add new features or improve existing ones, feel free to fork the repo and submit a PR.

📜 License

This project is licensed under the MIT License – free to use and modify.
