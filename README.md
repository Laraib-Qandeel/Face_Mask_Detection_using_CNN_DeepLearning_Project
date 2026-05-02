# 😷 Face Mask Detection System

This project implements a Convolutional Neural Network (CNN) based system for real-time face mask detection. The system can classify whether a person in an image or live camera feed is wearing a face mask or not. This is particularly useful for public health applications, ensuring compliance with mask mandates in various environments.

## ✨ Features

*   **Deep Learning Model:** Utilizes a custom-built CNN model trained on a diverse dataset of masked and unmasked faces.
*   **High Accuracy:** Achieves high accuracy in distinguishing between faces with and without masks.
*   **Streamlit Web Application:** Provides an intuitive and user-friendly web interface for real-time detection, allowing users to upload images or use their device's camera.
*   **Easy Deployment:** Designed for easy setup and deployment, including local execution or via tools like Ngrok for public access.
*   **Data Preprocessing:** Robust image preprocessing pipeline to ensure consistent input for the model.

## 🚀 Getting Started

These instructions will get you a copy of the project up and running on your local machine for development and testing purposes.

### Prerequisites

Make sure you have the following installed:

*   Python 3.8+
*   pip (Python package installer)
*   Git (for cloning the repository)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
    cd YOUR_REPO_NAME
    ```
    (Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub details)

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    (You will need to create a `requirements.txt` file based on your Colab environment, or manually install `tensorflow`, `streamlit`, `numpy`, `pillow`, `opencv-python`, `matplotlib`, `pyngrok`).

3.  **Download the Dataset:**
    The model is trained on the `omkargurav/face-mask-dataset` from Kaggle. You will need a `kaggle.json` file with your API credentials.

    *   Create a `kaggle.json` file (if you don't have one) by going to your Kaggle account settings and downloading the API key.
    *   Place `kaggle.json` in the `~/.kaggle/` directory.
    *   Run the following (or equivalent) commands to download and extract the dataset:
        ```bash
        kaggle datasets download -d omkargurav/face-mask-dataset
        unzip face-mask-dataset.zip -d data
        ```

4.  **Train the Model (Optional, if you want to retrain):**
    The `model.h5` file should be available in the repository. If you wish to retrain or modify the model, refer to the Colab notebook (`your_notebook_name.ipynb`) for the training script.

### Usage

1.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```

2.  **Access the application:**
    Open your web browser and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).

3.  **Use Ngrok for public access (Optional):**
    If you want to expose your Streamlit app to the internet, you can use `pyngrok`.

    *   Get an authtoken from [ngrok dashboard](https://dashboard.ngrok.com/get-started/your-authtoken).
    *   Set the authtoken (replace `YOUR_NGROK_AUTH_TOKEN`):
        ```python
        from pyngrok import ngrok
        ngrok.set_auth_token("YOUR_NGROK_AUTH_TOKEN")
        ```
    *   Run ngrok and your Streamlit app:
        ```python
        public_url = ngrok.connect(addr='8501')
        print('Public URL:', public_url)
        # Then run your streamlit app in the background
        # !streamlit run app.py &>/dev/null&
        ```

## 🖼️ Demo

Once the Streamlit application is running, you can:

*   **Upload an Image:** Click on "Upload Image" and select a picture from your device.
*   **Use Camera:** Choose "Use Camera" to take a live picture using your webcam.

_The application will then analyze the image and display whether a face mask is detected or not._

## 🛠️ Technologies Used

*   **Python**
*   **TensorFlow/Keras** - For building and training the CNN model.
*   **Streamlit** - For creating the interactive web application.
*   **Numpy** - For numerical operations.
*   **Pillow (PIL)** - For image processing.
*   **OpenCV (cv2)** - For image manipulation.
*   **Matplotlib** - For plotting and visualization.
*   **pyngrok** - For creating public URLs for the Streamlit app.

## 📝 License

This project is licensed under the MIT License - see the `LICENSE` file for details.

## 💬 Contact

Laraib Qandeel | ML Engineer

Feel free to reach out for any questions or collaborations!
