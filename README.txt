# Face Mask Detection using CNN

This project is a Face Mask Detection System using Convolutional Neural Networks (CNN). It automatically identifies whether a person in an image is wearing a mask or not. The model is trained on a labeled image dataset and achieves accurate classification. The system also includes a user-friendly Streamlit web interface, allowing users to upload images and receive instant predictions.



## Folder Structure

- `dataset/` - Contains images and XML annotations
- `utils/` - Scripts to process and load dataset
- `training/` - Model training code
- `model/` - Saved trained model
- `app.py` - Prediction script

## Setup

# create virtual environment
i have deleted it from folder right now
python -m venv env
env\Scripts\activate
pip install -r requirements.txt



# Required Python Libraries:
numpy

pandas

opencv-python

tensorflow

scikit-learn

streamlit

# You can install all dependencies using the following command:
pip install -r requirements.txt


## Or manually install each one:
pip install numpy pandas opencv-python tensorflow scikit-learn streamlit


## how to run code 
# for taining 
python training/train_model.py


# This will start the user interface where you can upload images and get mask detection results.
streamlit run app.py


## Input & Output Explanation
🔹 Input:
The model expects images of faces as input.

Images are provided via:

The dataset folder ./dataset/images (during training).

The Streamlit app UI (during prediction), where you can upload .jpg or .png files.

🔹 Output:
During training, the output is:

A trained model file saved as: ./model/face_mask_detector.keras

A classification report printed in the console showing:

Accuracy

Precision

Recall

F1-Score

During inference (via UI):

The uploaded image is displayed on the interface.

The prediction result is shown:

Mask (if a face mask is detected)

No Mask (if no face mask is detected)


# Classification Report:

              precision    recall  f1-score   support

     No Mask       0.62      0.47      0.54       179
        Mask       0.86      0.92      0.89       636

    accuracy                           0.82       815
   macro avg       0.74      0.69      0.71       815
weighted avg       0.81      0.82      0.81       815


## How to Test with New Data
 Using the Streamlit Interface
Run the app:

  "streamlit run app.py"

  A web interface will open in your browser.

Click the "Browse files" button to upload a new image (JPG or PNG format).

The model will:

Display the image.

Predict whether the person in the image is wearing a Mask or No Mask.

## Option 2: Using Python Script 
Replace 'path_to_new_image.jpg' with your test image path.