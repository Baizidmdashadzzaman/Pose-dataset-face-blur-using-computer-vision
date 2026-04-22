import cv2
import os

# Paths
input_folder = 'IMCSPD-Dataset/10_Sitting_Qiyam'
output_folder = 'IMCSPD-Dataset/10_Sitting_Qiyam_Blurred'

# Create output folder if it doesn't exist
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# Load the pre-trained face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def blur_faces(image_path, save_path):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        return

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Detect faces
    # scaleFactor and minNeighbors help tune sensitivity
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x, y, w, h) in faces:
        # Extract the face region
        face_roi = img[y:y+h, x:x+w]
        
        # Apply Gaussian Blur
        # (99, 99) is the kernel size; higher numbers = more blur
        blurred_face = cv2.GaussianBlur(face_roi, (99, 99), 30)
        
        # Put the blurred face back into the original image
        img[y:y+h, x:x+w] = blurred_face

    # Save the result
    cv2.imwrite(save_path, img)

# Process all images in the folder
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        print(f"Processing: {filename}")
        blur_faces(
            os.path.join(input_folder, filename),
            os.path.join(output_folder, filename)
        )

print("Done! Check the '10_Sitting_Qiyam_Blurred' folder.")
