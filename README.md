✋ Sign Language Detection using Python, OpenCV & Teachable Machine

A real-time Sign Language Detection System that recognizes hand gestures using:

- Python

- OpenCV (webcam processing)

- MediaPipe (hand tracking)

- Teachable Machine (gesture classification)

- TensorFlow + cvzone (model inference)



This project currently recognizes 4 hand signs:

- ✋ Hello

- 👊 Yes

- ✌️ Peace

- ❌✋ No



⭐ Features

- Real-time sign detection using webcam

- Automated image preprocessing (300×300 white background)

- Easy training using Google Teachable Machine

- Clean dataset collection script

- Works on low-end systems

- Easily extendable to more sign gestures



🧠 How the System Works

- MediaPipe detects the hand and extracts the bounding box

- The hand region is cropped & placed on a 300×300 white canvas

- The image is fed into a Teachable Machine model

- TensorFlow + cvzone classify the sign

- The result is displayed on the webcam feed

- This preprocessing ensures high accuracy and consistency.



🤖 Training the Model

- Go to Teachable Machine → Image Model

- Upload the images from each folder

- Train

- Export as Keras Model (.h5)

- Save keras_model.h5 and labels.txt in the Models/ folder


🧩 Tech Stack

- Python

- OpenCV

- MediaPipe

- CVZone

- TensorFlow

- Teachable Machine


🤝 Contributing

- Pull requests are welcome. Feel free to extend this project with more signs or a better model.